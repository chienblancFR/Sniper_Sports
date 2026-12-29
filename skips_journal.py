"""Journal des opportunités écartées — CLV et P&L fictif (1 unité).

Ne modifie aucune décision de pari. Une ligne = un sport + match + sélection.
Si le pari est pris plus tard, la ligne passe en PRIS et sort du suivi fictif.
"""
from __future__ import annotations

import csv
import ftplib
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

PA_DATA_DIR = "/home/chienblanc/data"

COLONNES = [
    "Date",
    "Sport",
    "ID_Match",
    "Kickoff",
    "Exterieur",
    "Domicile",
    "Ligue",
    "Marche",
    "Pari",
    "Handicap",
    "Selection",
    "Cote_Ref",
    "Cote_CLV",
    "CLV",
    "CLV_OK",
    "Edge_pct",
    "Vraie_Cote",
    "Raison",
    "Detail",
    "Mise_Fictive",
    "Statut",
    "Resultat",
    "PL_Fictif",
    "Score_Ext",
    "Score_Dom",
]

STATUT_ECARTE = "ECARTE"
STATUT_PRIS = "PRIS"
STATUTS_REGLES = {
    "GAGNE_FICTIF",
    "PERDU_FICTIF",
    "PUSH_FICTIF",
    "VOID_FICTIF",
    "HALF_GAGNE_FICTIF",
    "HALF_PERDU_FICTIF",
}


def env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on", "oui")


def skips_actif(prefix: str) -> bool:
    return env_bool(f"{prefix}_SKIPS_ACTIF", True)


def skips_edge_min_pct(prefix: str) -> float:
    try:
        return float(os.environ.get(f"{prefix}_SKIPS_EDGE_MIN", "0"))
    except (TypeError, ValueError):
        return 0.0


def chemin_skips(nom_csv: str) -> str:
    if os.path.isdir(PA_DATA_DIR):
        return os.path.join(PA_DATA_DIR, nom_csv)
    return nom_csv


def _cle(row: dict) -> tuple[str, str, str]:
    return (
        str(row.get("Sport") or ""),
        str(row.get("ID_Match") or ""),
        str(row.get("Pari") or ""),
    )


def _lire(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _ecrire(path: str, rows: list[dict]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in COLONNES})
    os.replace(tmp, path)


def _fnum(val, default=None):
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _clv(cote_ref, cote_clv):
    a, b = _fnum(cote_ref), _fnum(cote_clv)
    if a is None or b is None or a <= 1.0 or b <= 1.0:
        return ""
    return f"{(a / b) - 1.0:.4f}"


def enregistrer_skip(
    path: str,
    *,
    sport: str,
    id_match: str,
    pari: str,
    raison: str,
    cote_ref=None,
    edge_pct=None,
    kickoff: str = "",
    exterieur: str = "",
    domicile: str = "",
    ligue: str = "",
    marche: str = "",
    handicap: str = "",
    selection: str = "",
    vraie_cote=None,
    detail: str = "",
    edge_min_pct: float = 0.0,
    maj_cloture: bool = True,
) -> bool:
    """Upsert d'une opportunité écartée. Retourne True si écrit."""
    rows = _lire(path)
    ok = _upsert_skip(
        rows, sport=sport, id_match=id_match, pari=pari, raison=raison, cote_ref=cote_ref,
        edge_pct=edge_pct, kickoff=kickoff, exterieur=exterieur, domicile=domicile,
        ligue=ligue, marche=marche, handicap=handicap, selection=selection,
        vraie_cote=vraie_cote, detail=detail, edge_min_pct=edge_min_pct,
        maj_cloture=maj_cloture,
    )
    if ok:
        _ecrire(path, rows)
    return ok


def enregistrer_skips_batch(path: str, items: list[dict], pris=None, sport: str = "") -> int:
    """Upserts groupés (mêmes arguments que enregistrer_skip) + marquage PRIS, 1 lecture / 1 écriture."""
    rows = _lire(path)
    n = sum(1 for kw in items if _upsert_skip(rows, **kw))
    for id_match, pari in pris or []:
        key = (str(sport), str(id_match), str(pari))
        for row in rows:
            if _cle(row) == key and row.get("Statut") == STATUT_ECARTE:
                row["Statut"] = STATUT_PRIS
                n += 1
    if n:
        _ecrire(path, rows)
    return n


def _upsert_skip(
    rows: list[dict],
    *,
    sport: str,
    id_match: str,
    pari: str,
    raison: str,
    cote_ref=None,
    edge_pct=None,
    kickoff: str = "",
    exterieur: str = "",
    domicile: str = "",
    ligue: str = "",
    marche: str = "",
    handicap: str = "",
    selection: str = "",
    vraie_cote=None,
    detail: str = "",
    edge_min_pct: float = 0.0,
    maj_cloture: bool = True,
) -> bool:
    edge = _fnum(edge_pct)
    if edge is not None and edge < edge_min_pct:
        return False
    cote = _fnum(cote_ref)
    key = (str(sport), str(id_match), str(pari))
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    for row in rows:
        if _cle(row) != key:
            continue
        if row.get("Statut") in STATUTS_REGLES or row.get("Statut") == STATUT_PRIS:
            return False
        if maj_cloture and cote and cote > 1.0:
            row["Cote_CLV"] = f"{cote:.3f}"
            row["CLV"] = _clv(row.get("Cote_Ref"), cote)
            row["CLV_OK"] = "OUI" if row.get("CLV") != "" else "NON"
        if edge is not None:
            row["Edge_pct"] = f"{edge:.2f}"
        row["Raison"] = raison
        if detail:
            row["Detail"] = detail
        row["Date"] = now
        return True

    row = {c: "" for c in COLONNES}
    row.update({
        "Date": now,
        "Sport": sport,
        "ID_Match": str(id_match),
        "Kickoff": kickoff or "",
        "Exterieur": exterieur or "",
        "Domicile": domicile or "",
        "Ligue": ligue or "",
        "Marche": marche or "",
        "Pari": str(pari),
        "Handicap": "" if handicap is None else str(handicap),
        "Selection": selection or "",
        "Cote_Ref": f"{cote:.3f}" if cote and cote > 1.0 else "",
        "Cote_CLV": f"{cote:.3f}" if cote and cote > 1.0 else "",
        "CLV": "0.0000" if cote and cote > 1.0 else "",
        "CLV_OK": "NON",
        "Edge_pct": f"{edge:.2f}" if edge is not None else "",
        "Vraie_Cote": f"{float(vraie_cote):.3f}" if _fnum(vraie_cote) else "",
        "Raison": raison,
        "Detail": detail or "",
        "Mise_Fictive": "1.00",
        "Statut": STATUT_ECARTE,
        "Resultat": "",
        "PL_Fictif": "",
    })
    rows.append(row)
    return True


def marquer_pris(path: str, sport: str, id_match: str, pari: str) -> None:
    rows = _lire(path)
    key = (str(sport), str(id_match), str(pari))
    changed = False
    for row in rows:
        if _cle(row) == key and row.get("Statut") == STATUT_ECARTE:
            row["Statut"] = STATUT_PRIS
            changed = True
    if changed:
        _ecrire(path, rows)


def actualiser_clv(path: str, lookup_close) -> int:
    """lookup_close(row) -> cote close ou None. Ne touche que les ECARTE."""
    rows = _lire(path)
    n = 0
    for row in rows:
        if row.get("Statut") != STATUT_ECARTE:
            continue
        try:
            cote = lookup_close(row)
        except Exception:
            cote = None
        cote_f = _fnum(cote)
        if cote_f is None or cote_f <= 1.0:
            continue
        prev = _fnum(row.get("Cote_CLV"))
        if prev is not None and abs(prev - cote_f) < 1e-9 and row.get("CLV_OK") == "OUI":
            continue
        row["Cote_CLV"] = f"{cote_f:.3f}"
        row["CLV"] = _clv(row.get("Cote_Ref"), cote_f)
        row["CLV_OK"] = "OUI" if row.get("CLV") != "" else "NON"
        n += 1
    if n:
        _ecrire(path, rows)
    return n


def pl_depuis_multiplicateur(mult: float, mise: float = 1.0) -> float:
    return round(float(mult) * float(mise), 2)


def regler_skips(path: str, settle_fn) -> int:
    """settle_fn(row) -> dict|None avec statut, resultat, pl, score_ext, score_dom."""
    rows = _lire(path)
    n = 0
    for row in rows:
        if row.get("Statut") != STATUT_ECARTE:
            continue
        try:
            res = settle_fn(row)
        except Exception:
            res = None
        if not res:
            continue
        row["Statut"] = res.get("statut") or STATUT_ECARTE
        row["Resultat"] = res.get("resultat") or ""
        row["PL_Fictif"] = res.get("pl") if res.get("pl") is not None else ""
        if res.get("score_ext") is not None:
            row["Score_Ext"] = str(res["score_ext"])
        if res.get("score_dom") is not None:
            row["Score_Dom"] = str(res["score_dom"])
        n += 1
    if n:
        _ecrire(path, rows)
    return n


def kickoff_passe(kickoff: str, marge_heures: float = 0.0) -> bool:
    if not kickoff:
        return False
    try:
        raw = str(kickoff).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= dt
    except ValueError:
        return False


def publier_skips(path: str) -> None:
    """Miroir PA + FTP optionnel, même schéma que les journaux de paris."""
    if not path or not os.path.isfile(path):
        return
    nom = os.path.basename(path)
    try:
        if os.path.isdir(PA_DATA_DIR):
            dest_data = os.path.join(PA_DATA_DIR, nom)
            if os.path.abspath(path) != os.path.abspath(dest_data):
                shutil.copy2(path, dest_data)
            home_copy = os.path.join(os.path.expanduser("~"), nom)
            if os.path.abspath(path) != os.path.abspath(home_copy):
                shutil.copy2(path, home_copy)
            return
    except OSError:
        pass
    user = os.environ.get("PA_FTP_USER", "")
    password = os.environ.get("PA_FTP_PASSWORD", "")
    if not user or not password:
        return
    host = os.environ.get("PA_FTP_HOST", "ftp.pythonanywhere.com")
    remote_dir = os.environ.get("PA_FTP_REMOTE_DIR", "/home/chienblanc/data")
    try:
        with ftplib.FTP(host, timeout=30) as ftp:
            ftp.login(user, password)
            try:
                ftp.cwd(remote_dir)
            except ftplib.error_perm:
                pass
            with open(path, "rb") as f:
                ftp.storbinary(f"STOR {nom}", f)
    except Exception:
        pass


def _candidats_dashboard(nom_csv: str) -> list[str]:
    paths = []
    if os.path.isdir(PA_DATA_DIR):
        paths.append(os.path.join(PA_DATA_DIR, nom_csv))
    paths.append(os.path.join(os.path.expanduser("~"), nom_csv))
    root = Path(__file__).resolve().parent
    paths.append(str(root / nom_csv))
    paths.append(os.path.join(os.getcwd(), nom_csv))
    seen, out = set(), []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def charger_skips_df(nom_csv: str, url: str | None = None):
    import pandas as pd
    from io import BytesIO

    best = None
    best_mtime = -1.0
    for path in _candidats_dashboard(nom_csv):
        if not os.path.isfile(path):
            continue
        try:
            mtime = os.path.getmtime(path)
            df = pd.read_csv(path, encoding="utf-8")
            if mtime >= best_mtime:
                best, best_mtime = df, mtime
        except Exception:
            continue
    if best is not None:
        return best
    if url:
        try:
            import requests
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                return pd.read_csv(BytesIO(r.content), encoding="utf-8")
        except Exception:
            pass
    return None


def afficher_section_skips(nom_csv: str, url: str | None = None, titre: str = "Opportunités écartées") -> None:
    """Section Streamlit : pris vs écartés, sans toucher aux KPI du journal réel."""
    import pandas as pd
    import streamlit as st

    st.markdown("---")
    st.subheader(f"🧪 {titre}")
    st.caption(
        "Suivi fictif à 1 unité. Un écarté n'entre jamais dans la bankroll. "
        "Si le filtre a raison, le CLV / P&L fictif des écartés doit être moins bon que celui des paris pris."
    )
    df = charger_skips_df(nom_csv, url=url)
    if df is None or df.empty:
        st.info(f"Pas encore de `{nom_csv}` — le bot l'écrira au prochain scan.")
        return

    df = df.copy()
    if "Statut" in df.columns:
        df["Statut"] = df["Statut"].astype(str).str.strip()
    for col in ("Edge_pct", "CLV", "PL_Fictif", "Cote_Ref", "Cote_CLV"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    pris = df[df["Statut"] == STATUT_PRIS] if "Statut" in df.columns else df.iloc[0:0]
    ouverts = df[df["Statut"] == STATUT_ECARTE] if "Statut" in df.columns else df.iloc[0:0]
    regles = df[df["Statut"].isin(STATUTS_REGLES)] if "Statut" in df.columns else df.iloc[0:0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Écartés suivis", len(df) - len(pris))
    c2.metric("Encore ouverts", len(ouverts))
    c3.metric("Réglés (fictif)", len(regles))
    if not regles.empty and "PL_Fictif" in regles.columns:
        pl = regles["PL_Fictif"].dropna()
        c4.metric("P&L fictif 1u", f"{pl.sum():+.2f} u" if not pl.empty else "n/a")
    else:
        c4.metric("P&L fictif 1u", "n/a")
    clv_src = df[df["CLV_OK"].astype(str).str.upper().eq("OUI")] if "CLV_OK" in df.columns else df.iloc[0:0]
    if not clv_src.empty and "CLV" in clv_src.columns:
        c5.metric("CLV moy. écartés", f"{100 * clv_src['CLV'].mean():+.2f} %")
    else:
        c5.metric("CLV moy. écartés", "n/a")

    if "Raison" in df.columns and not regles.empty:
        agg = (
            regles.groupby("Raison", dropna=False)
            .agg(
                N=("Raison", "count"),
                PL=("PL_Fictif", "sum"),
                CLV=("CLV", "mean"),
                Edge=("Edge_pct", "mean"),
            )
            .reset_index()
            .sort_values("N", ascending=False)
        )
        if "CLV" in agg.columns:
            agg["CLV"] = (agg["CLV"] * 100).round(2)
        if "PL" in agg.columns:
            agg["PL"] = agg["PL"].round(2)
        if "Edge" in agg.columns:
            agg["Edge"] = agg["Edge"].round(2)
        st.markdown("**Par raison d'écart**")
        st.dataframe(agg, use_container_width=True, hide_index=True)

    cols = [c for c in (
        "Date", "Exterieur", "Domicile", "Pari", "Raison", "Edge_pct",
        "Cote_Ref", "Cote_CLV", "CLV", "Statut", "PL_Fictif",
    ) if c in df.columns]
    vue = df[df["Statut"] != STATUT_PRIS] if "Statut" in df.columns else df
    if "Date" in vue.columns:
        vue = vue.sort_values("Date", ascending=False)
    st.dataframe(vue[cols].head(40), use_container_width=True, hide_index=True)
