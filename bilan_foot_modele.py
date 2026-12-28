"""
Bilan du nouveau modèle foot : modèle contre marché, timing, chemin de cote.

  python bilan_foot_modele.py
  python bilan_foot_modele.py --csv historique_sniper.csv --snapshots snapshots_foot.csv --out bilan_foot_modele.txt
"""
from __future__ import annotations

import argparse
import math
import os
from io import StringIO

import numpy as np
import pandas as pd

URL_JOURNAL = "https://chienblanc.pythonanywhere.com/data/historique_sniper.csv"
URL_SNAPSHOTS = "https://chienblanc.pythonanywhere.com/data/snapshots_foot.csv"
N_CLEV_CONCLUSION = 200
_ROOT = os.path.dirname(os.path.abspath(__file__))

BANDES_TIMING = (
    (-np.inf, 6, "<6h"),
    (6, 24, "6-24h"),
    (24, 72, "24-72h"),
    (72, np.inf, ">72h"),
)
BANDES_LIMITE = (
    (-np.inf, 500, "<500"),
    (500, 1000, "500-999"),
    (1000, 3000, "1000-2999"),
    (3000, 10000, "3000-9999"),
    (10000, np.inf, ">=10000"),
)


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _lire_csv(chemin: str | None, url: str, exiger_version: bool = False) -> pd.DataFrame:
    candidats = []
    if chemin:
        candidats.append(chemin)
    else:
        candidats.extend([
            os.path.join("/home/chienblanc/data", os.path.basename(url)),
            os.path.join(_ROOT, os.path.basename(url)),
        ])
    for p in candidats:
        if not p or not os.path.isfile(p):
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        if exiger_version and "Version_Modele" not in df.columns:
            continue
        return df
    import requests
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.content.decode("utf-8-sig")))


def _bande(val, bandes) -> str:
    if val is None or pd.isna(val):
        return "inconnu"
    for lo, hi, lab in bandes:
        if lo <= float(val) < hi:
            return lab
    return "inconnu"


def _ic95(vals) -> tuple[int, float, float, float]:
    v = _num(pd.Series(vals)).dropna()
    n = int(len(v))
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan")
    moy = float(v.mean())
    if n < 2 or float(v.std(ddof=1)) <= 0:
        return n, moy, float("nan"), float("nan")
    se = float(v.std(ddof=1)) / math.sqrt(n)
    return n, moy, moy - 1.96 * se, moy + 1.96 * se


def _cote_clv(s: pd.Series) -> pd.Series:
    v = _num(s)
    return v.where(v != 0)


def preparer_snapshots(snap: pd.DataFrame) -> pd.DataFrame:
    if snap is None or snap.empty:
        return pd.DataFrame()
    s = snap.copy()
    s["Ts"] = pd.to_datetime(s["Ts"], utc=True, errors="coerce")
    s["Cote"] = _num(s["Cote"])
    s["Ligne"] = _num(s["Ligne"])
    s["Event_ID"] = s["Event_ID"].astype(str)
    s["Marche"] = s["Marche"].astype(str)
    s["Selection"] = s["Selection"].astype(str)
    if "Limite_Pinnacle" in s.columns:
        s["Limite_Pinnacle"] = _num(s["Limite_Pinnacle"])
    else:
        s["Limite_Pinnacle"] = np.nan
    return s.dropna(subset=["Ts", "Cote"])


def _chemin_pari(pari: pd.Series, snap: pd.DataFrame) -> dict:
    out = {
        "chemin_complet": False,
        "cote_min_apres": np.nan,
        "cote_max_apres": np.nan,
        "mouvement": "inconnu",
        "h_ouverture_prise": np.nan,
        "h_prise_cloture": np.nan,
        "marge_cloture": np.nan,
        "marge_connue": False,
        "n_snapshots": 0,
        "limite_ouverture": np.nan,
        "limite_prise": np.nan,
        "limite_cloture": np.nan,
        "limite_connue": False,
    }
    if snap.empty or not pari.get("Event_ID") or pd.isna(pari.get("Event_ID")):
        return out
    eid = str(pari["Event_ID"])
    marche = str(pari.get("Marche") or "")
    sel = str(pari.get("Equipe") or "")
    ligne = pari.get("Handicap")
    sous = snap[(snap["Event_ID"] == eid) & (snap["Marche"] == marche) & (snap["Selection"] == sel)]
    if pd.notna(ligne):
        meme = sous[np.isclose(sous["Ligne"], float(ligne), atol=0.01)]
        if not meme.empty:
            sous = meme
    sous = sous.sort_values("Ts")
    out["n_snapshots"] = int(len(sous))
    if sous.empty:
        return out
    _limites_depuis_snapshots(out, sous, pari)

    ts_prise = pd.to_datetime(pari.get("Date"), utc=True, errors="coerce")
    ts_ko = pd.to_datetime(pari.get("Kickoff"), utc=True, errors="coerce")
    if pd.notna(ts_prise):
        apres = sous[sous["Ts"] >= ts_prise]
    else:
        apres = sous
    if ts_ko is not pd.NaT and pd.notna(ts_ko):
        apres = apres[apres["Ts"] <= ts_ko]
    if not apres.empty:
        out["cote_min_apres"] = float(apres["Cote"].min())
        out["cote_max_apres"] = float(apres["Cote"].max())

    cote_prise = pari.get("Cote_Prise")
    cote_close = pari.get("Cote_Cloture")
    ligne_changee = pari.get("Ligne_Changee")
    if pd.notna(ligne_changee) and int(ligne_changee) == 1:
        out["mouvement"] = "ligne changee"
    elif pd.notna(cote_prise) and pd.notna(cote_close) and float(cote_close) > 1:
        if float(cote_close) < float(cote_prise) - 0.005:
            out["mouvement"] = "pour nous"
        elif float(cote_close) > float(cote_prise) + 0.005:
            out["mouvement"] = "contre nous"
        else:
            out["mouvement"] = "stable"

    ouv = sous.iloc[0]["Ts"]
    if pd.notna(ts_prise) and pd.notna(ouv):
        out["h_ouverture_prise"] = round((ts_prise - ouv).total_seconds() / 3600.0, 2)
    if pd.notna(ts_prise) and pd.notna(ts_ko):
        out["h_prise_cloture"] = round((ts_ko - ts_prise).total_seconds() / 3600.0, 2)

    # Marge de clôture : dernier prix des deux côtés, même ligne, avant le KO.
    marche_evt = snap[(snap["Event_ID"] == eid) & (snap["Marche"] == marche)]
    if pd.notna(ts_ko):
        marche_evt = marche_evt[marche_evt["Ts"] <= ts_ko]
    if not marche_evt.empty and pd.notna(ligne):
        last = marche_evt.sort_values("Ts").groupby("Selection", as_index=False).tail(1)
        if marche == "totals":
            cote_sel = last[last["Selection"] == sel]
            autre = last[last["Selection"] != sel]
        else:
            cote_sel = last[last["Selection"] == sel]
            autre = last[last["Selection"] != sel]
        if len(cote_sel) == 1 and len(autre) >= 1:
            c1 = float(cote_sel.iloc[0]["Cote"])
            # Pour un handicap, le côté opposé porte la ligne inverse.
            if marche == "spreads":
                autre = autre[np.isclose(autre["Ligne"], -float(ligne), atol=0.01)]
            else:
                autre = autre[np.isclose(autre["Ligne"], float(ligne), atol=0.01)]
            if c1 > 1 and len(autre) >= 1 and float(autre.iloc[0]["Cote"]) > 1:
                c2 = float(autre.iloc[0]["Cote"])
                out["marge_cloture"] = round(1.0 / c1 + 1.0 / c2 - 1.0, 4)
                out["marge_connue"] = True

    out["chemin_complet"] = bool(
        out["n_snapshots"] > 0
        and pd.notna(pari.get("Cote_Ouverture"))
        and pd.notna(cote_prise)
        and pd.notna(cote_close)
        and float(cote_close) > 1
    )
    return out


def _limites_depuis_snapshots(out: dict, sous: pd.DataFrame, pari: pd.Series) -> None:
    """Reconstruit les limites Pinnacle sans jamais regarder un snapshot après la prise."""
    if "Limite_Pinnacle" not in sous.columns:
        return
    avec_lim = sous[sous["Limite_Pinnacle"].notna() & (sous["Limite_Pinnacle"] > 0)]
    if avec_lim.empty:
        return
    out["limite_ouverture"] = float(avec_lim.iloc[0]["Limite_Pinnacle"])
    ts_prise = pd.to_datetime(pari.get("Date"), utc=True, errors="coerce")
    ts_ko = pd.to_datetime(pari.get("Kickoff"), utc=True, errors="coerce")
    if pd.notna(ts_prise):
        avant_prise = avec_lim[avec_lim["Ts"] <= ts_prise]
        if not avant_prise.empty:
            out["limite_prise"] = float(avant_prise.iloc[-1]["Limite_Pinnacle"])
            out["limite_connue"] = True
    if pd.notna(ts_ko):
        avant_ko = avec_lim[avec_lim["Ts"] <= ts_ko]
        if not avant_ko.empty:
            out["limite_cloture"] = float(avant_ko.iloc[-1]["Limite_Pinnacle"])


def enrichir(journal: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par pari du nouveau modèle, avec les champs de bilan."""
    if journal is None or journal.empty:
        return pd.DataFrame()
    d = journal.copy()
    version = d.get("Version_Modele", pd.Series("", index=d.index)).fillna("").astype(str).str.strip()
    d = d[version.ne("") & version.ne("nan")].copy()
    if d.empty:
        return d
    for c in (
        "Handicap", "Cote_Prise", "Cote_Cloture", "Cote_Ouverture", "Ligne_Ouverture",
        "Ligne_Cloture", "Ligne_Changee", "Edge", "Prob_Modele", "P_Novig_Prise",
        "CLV", "CLV_Novig", "Lambda_Dom", "Lambda_Ext", "Heures_Avant_KO",
        "Mise", "Profit_Unites",
    ):
        if c in d.columns:
            d[c] = _num(d[c])
    d["Marche"] = d.get("Marche", pd.Series("", index=d.index)).astype(str)
    d["ligue"] = d.get("Ligue", pd.Series("", index=d.index)).astype(str).str.split(" [", regex=False).str[0]
    d["clv"] = _cote_clv(d["CLV"]) if "CLV" in d.columns else np.nan
    d["clev"] = _num(d["CLV_Novig"]) if "CLV_Novig" in d.columns else np.nan
    d["lambda_total"] = d["Lambda_Dom"] + d["Lambda_Ext"]
    d["cote_modele"] = np.where(
        d["Marche"].eq("totals"),
        np.where(d["Equipe"].astype(str).str.lower().eq("over"), "Over", "Under"),
        np.where(d["Handicap"] < 0, "favori", np.where(d["Handicap"] > 0, "outsider", "pick")),
    )
    ecart = []
    for _, r in d.iterrows():
        if r["Marche"] == "totals" and pd.notna(r["lambda_total"]) and pd.notna(r["Handicap"]):
            ecart.append(float(r["lambda_total"]) - float(r["Handicap"]))
        elif pd.notna(r.get("Lambda_Dom")) and pd.notna(r.get("Lambda_Ext")) and pd.notna(r.get("Handicap")):
            dom = str(r.get("Equipe_Dom") or "")
            marge = float(r["Lambda_Dom"]) - float(r["Lambda_Ext"])
            if str(r.get("Equipe")) != dom:
                marge = -marge
            ecart.append(marge + float(r["Handicap"]))
        else:
            ecart.append(np.nan)
    d["ecart_modele_marche"] = ecart
    d["ecart_proba"] = d["Prob_Modele"] - d["P_Novig_Prise"]
    d["bande_timing"] = d["Heures_Avant_KO"].map(lambda v: _bande(v, BANDES_TIMING))
    d["bande_ecart"] = d["ecart_modele_marche"].map(
        lambda v: "inconnu" if pd.isna(v) else ("modele sous marche" if v < -0.15 else ("modele au-dessus" if v > 0.15 else "proche"))
    )
    snap = preparer_snapshots(snapshots)
    chemins = [_chemin_pari(r, snap) for _, r in d.iterrows()]
    extra = pd.DataFrame(chemins, index=d.index)
    d = pd.concat([d, extra], axis=1)
    d["limite_connue"] = d["limite_connue"].fillna(False).astype(bool)
    d["liquidite_disponible"] = d["limite_connue"]
    d["liquidite"] = np.where(d["limite_connue"], d["limite_prise"], np.nan)
    d["bande_limite"] = d["limite_prise"].map(
        lambda v: "inconnue" if pd.isna(v) else _bande(v, BANDES_LIMITE)
    )
    return d


def _ligne_groupe(nom: str, g: pd.DataFrame) -> dict:
    n_clv, clv, clv_lo, clv_hi = _ic95(g["clv"])
    n_clev, clev, clev_lo, clev_hi = _ic95(g["clev"])
    reg = g[g["Statut"].isin(["WON", "LOST", "HALF-WON", "HALF-LOST", "VOID"])] if "Statut" in g.columns else g.iloc[0:0]
    mise = float(reg["Mise"].sum()) if len(reg) and "Mise" in reg.columns else 0.0
    pl = float(reg["Profit_Unites"].sum()) if len(reg) and "Profit_Unites" in reg.columns else 0.0
    baisse = g["mouvement"].eq("contre nous")
    connus = g["mouvement"].isin(["contre nous", "pour nous", "stable"])
    return {
        "Segment": nom,
        "Paris": int(len(g)),
        "n CLV": n_clv,
        "CLV brute (%)": None if n_clv == 0 else round(100 * clv, 2),
        "n CLEV": n_clev,
        "CLEV (%)": None if n_clev == 0 else round(100 * clev, 2),
        "IC95 CLEV bas (%)": None if not np.isfinite(clev_lo) else round(100 * clev_lo, 2),
        "IC95 CLEV haut (%)": None if not np.isfinite(clev_hi) else round(100 * clev_hi, 2),
        "Edge moy (%)": None if g["Edge"].dropna().empty else round(100 * float(g["Edge"].mean()), 2),
        "Ecart modele-marche": None if g["ecart_modele_marche"].dropna().empty else round(float(g["ecart_modele_marche"].mean()), 3),
        "% contre nous": None if not connus.any() else round(100 * float(baisse[connus].mean()), 1),
        "ROI (%)": None if mise <= 0 else round(100 * pl / mise, 1),
        "n limite": int(g["limite_prise"].notna().sum()) if "limite_prise" in g.columns else 0,
        "Limite med": (
            None if "limite_prise" not in g.columns or g["limite_prise"].dropna().empty
            else round(float(g["limite_prise"].median()), 0)
        ),
        "% limite <500": (
            None if "limite_prise" not in g.columns or g["limite_prise"].dropna().empty
            else round(100 * float((g["limite_prise"].dropna() < 500).mean()), 1)
        ),
    }


def tableaux(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if d is None or d.empty:
        return {}
    out = {}
    axes = {
        "ligue": "ligue",
        "marche": "Marche",
        "cote": "cote_modele",
        "timing": "bande_timing",
        "ecart": "bande_ecart",
        "mouvement": "mouvement",
        "liquidite": "bande_limite",
    }
    for nom, col in axes.items():
        rows = [_ligne_groupe(str(k), g) for k, g in d.groupby(col, dropna=False)]
        out[nom] = pd.DataFrame(rows).sort_values("Paris", ascending=False)
    croise = []
    for (lig, marche, cote), g in d.groupby(["ligue", "Marche", "cote_modele"], dropna=False):
        row = _ligne_groupe(f"{lig} | {marche} | {cote}", g)
        croise.append(row)
    out["ligue_marche_cote"] = pd.DataFrame(croise).sort_values("Paris", ascending=False)
    return out


def rapport_texte(d: pd.DataFrame) -> str:
    if d is None or d.empty:
        return "Aucun pari du nouveau modele."
    n_clev = int(d["clev"].notna().sum())
    L = [
        "=== BILAN NOUVEAU MODELE FOOT ===",
        f"Paris : {len(d)} | CLEV : {n_clev}",
        (
            f"Limites Pinnacle connues a la prise : {int(d['limite_connue'].sum())} / {len(d)}"
            if "limite_connue" in d.columns else
            "Limites Pinnacle : inconnues. Snapshots trop anciens, ou bot pas encore redeploye."
        ),
        f"Chemins complets : {int(d['chemin_complet'].sum())} / {len(d)}",
        f"Marges de cloture connues : {int(d['marge_connue'].sum())} / {len(d)}",
        "La limite Pinnacle monte souvent par paliers a l'approche du KO : la lire avec le timing.",
    ]
    if "limite_connue" in d.columns and int(d["limite_connue"].sum()) == 0:
        L.append(
            "Aucune limite reconstruite : snapshots trop anciens, ou bot pas encore redeploye. "
            "Les paris deja pris restent inconnus tant qu'un backfill historique n'est pas fait."
        )
    if n_clev < N_CLEV_CONCLUSION:
        n, moy, lo, hi = _ic95(d["clev"])
        ic = "N/A" if not np.isfinite(lo) else f"[{100*lo:+.2f} % ; {100*hi:+.2f} %]"
        moy_txt = "N/A" if not np.isfinite(moy) else f"{100*moy:+.2f} %"
        L.append(
            f"Trop tot pour conclure : {n_clev} CLEV, il en faut {N_CLEV_CONCLUSION}. "
            f"CLEV actuelle {moy_txt}, IC95 {ic}."
        )
    tabs = tableaux(d)
    for titre, cle in (
        ("Par ligue", "ligue"),
        ("Par marche", "marche"),
        ("Par cote", "cote"),
        ("Par timing", "timing"),
        ("Par ecart modele-marche", "ecart"),
        ("Par mouvement apres la prise", "mouvement"),
        ("Par limite Pinnacle a la prise", "liquidite"),
    ):
        L += ["", titre, tabs[cle].to_string(index=False)]
    L += ["", "Par ligue, marche et cote", tabs["ligue_marche_cote"].head(40).to_string(index=False)]
    return "\n".join(L)


def charger(csv_path: str | None = None, snap_path: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    journal = _lire_csv(csv_path, URL_JOURNAL, exiger_version=True)
    try:
        snap = _lire_csv(snap_path, URL_SNAPSHOTS)
    except Exception:
        snap = pd.DataFrame()
    return journal, snap


def afficher_bilan(df_journal: pd.DataFrame, snapshots: pd.DataFrame) -> None:
    import streamlit as st

    d = enrichir(df_journal, snapshots)
    st.subheader("Bilan modele, timing, marche")
    if d.empty:
        st.info("Aucun pari du nouveau modele dans ce filtre.")
        return
    n_lim = int(d["limite_connue"].sum()) if "limite_connue" in d.columns else 0
    st.caption(
        "Limite Pinnacle reconstruite depuis les snapshots, au dernier etat connu avant la prise. "
        "Elle monte souvent par paliers a l'approche du KO : la lire avec le timing. "
        "Conclusion seulement a partir de 200 CLEV."
    )
    if n_lim == 0:
        st.info(
            "Aucune limite Pinnacle reconstruite : snapshots trop anciens, ou bot pas encore redeploye. "
            "Les paris deja pris restent inconnus tant qu'un backfill historique n'est pas fait."
        )
    n_clev = int(d["clev"].notna().sum())
    c = st.columns(5)
    c[0].metric("Paris nouveau modele", len(d))
    c[1].metric("CLEV", n_clev)
    c[2].metric("Chemins complets", int(d["chemin_complet"].sum()))
    c[3].metric("Limites connues", n_lim)
    c[4].metric("Marges connues", int(d["marge_connue"].sum()))
    tabs = tableaux(d)
    choix = st.selectbox(
        "Decoupage",
        ["ligue", "marche", "cote", "timing", "ecart", "mouvement", "liquidite", "ligue_marche_cote"],
        format_func=lambda x: {
            "ligue": "Ligue",
            "marche": "Marche",
            "cote": "Cote",
            "timing": "Timing",
            "ecart": "Ecart modele-marche",
            "mouvement": "Mouvement apres la prise",
            "liquidite": "Limite Pinnacle",
            "ligue_marche_cote": "Ligue, marche et cote",
        }[x],
        key="bilan_foot_decoupage",
    )
    st.dataframe(tabs[choix], use_container_width=True, hide_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--snapshots", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--csv-out", default=None)
    args = ap.parse_args()
    journal, snap = charger(args.csv, args.snapshots)
    d = enrichir(journal, snap)
    texte = rapport_texte(d)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(texte + "\n")
        print(f"Rapport ecrit -> {args.out}")
    else:
        print(texte)
    if args.csv_out and not d.empty:
        cols = [
            "Date", "ligue", "Marche", "Equipe", "Handicap", "Cote_Prise", "Heures_Avant_KO",
            "clv", "clev", "Edge", "lambda_total", "ecart_modele_marche", "ecart_proba",
            "mouvement", "cote_min_apres", "cote_max_apres", "marge_cloture", "marge_connue",
            "chemin_complet", "limite_ouverture", "limite_prise", "limite_cloture",
            "limite_connue", "bande_limite", "liquidite", "Version_Modele",
        ]
        d[[c for c in cols if c in d.columns]].to_csv(args.csv_out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
