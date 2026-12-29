"""
Analyse de fin de saison régulière MLB — rapport pro depuis les journaux sniper.

Usage (après le 27/09, ou snapshot préliminaire) :
  python analyze_mlb_saison.py
  python analyze_mlb_saison.py --backup
  python analyze_mlb_saison.py --fin 2026-09-27 --out rapport_mlb_2026.txt

Sources (ordre) : MLB_HISTORIQUE_FG/F5 → fichiers locaux → URL PA.
"""
from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from config_env import load_project_env

load_project_env("mlb")

ROOT = Path(__file__).resolve().parent
MLB_SAISON_TAG = os.environ.get("MLB_SAISON_TAG", "SEC2027").strip() or "SEC2027"
FICHIER_FG = os.environ.get("MLB_FICHIER_FG", f"sniper_history_{MLB_SAISON_TAG}.csv")
FICHIER_F5 = os.environ.get("MLB_FICHIER_F5", f"sniper_history_f5_{MLB_SAISON_TAG}.csv")
URL_FG = os.environ.get(
    "MLB_URL_FG",
    f"https://chienblanc.pythonanywhere.com/data/{FICHIER_FG}",
)
URL_F5 = os.environ.get(
    "MLB_URL_F5",
    f"https://chienblanc.pythonanywhere.com/data/{FICHIER_F5}",
)
CAPITAL_INITIAL = float(os.environ.get("MLB_BANKROLL", "100"))
# Bilan fin de saison 2026 : forcer MLB_SAISON_TAG=SEC2026 + MLB_SAISON_FIN=2026-09-27
SAISON_FIN_DEFAUT = os.environ.get("MLB_SAISON_FIN", "2027-09-30")

MIN_N_GARDER = 80
MIN_N_COUPER = 80


def _reparer_encodage(val) -> str:
    if not isinstance(val, str):
        return str(val)
    try:
        return val.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return val


def _statut_pari(val) -> str:
    s = _reparer_encodage(str(val)).strip().upper()
    if "GAGN" in s:
        return "GAGNE"
    if "PERDU" in s:
        return "PERDU"
    if "REMBOURS" in s or "VOID" in s or "PUSH" in s:
        return "VOID"
    if "ATTENTE" in s or s in ("PENDING", "OPEN"):
        return "PENDING"
    return "OTHER"


def _parse_edge(val) -> float | None:
    try:
        return float(str(val).strip().replace("%", "").replace(",", "."))
    except (TypeError, ValueError):
        return None


def _type_pari(pari: str) -> str:
    u = str(pari).upper()
    if "OVER" in u or "UNDER" in u:
        return "Over/Under"
    return "Moneyline"


def _score_journal(df: pd.DataFrame, mtime: float) -> tuple:
    n_attente = 0
    if "Result" in df.columns:
        n_attente = int(df["Result"].astype(str).str.contains("ATTENTE|PENDING|OPEN", case=False, na=False).sum())
    return (len(df), n_attente, mtime)


def _charger_csv(url: str, fichier: str, env_key: str) -> tuple[pd.DataFrame, str]:
    candidats = []
    if os.environ.get(env_key):
        candidats.append(Path(os.environ[env_key]))
    candidats.extend([
        ROOT / fichier,
        Path.cwd() / fichier,
        Path.home() / fichier,
        Path("/home/chienblanc/data") / fichier,
    ])
    best_df, best_src, best_score = None, None, (-1, -1, -1.0)
    vus = set()
    for path in candidats:
        if path in vus or not path.is_file():
            continue
        vus.add(path)
        df = pd.read_csv(path)
        if df.empty:
            continue
        score = _score_journal(df, path.stat().st_mtime)
        if score > best_score:
            best_df, best_src, best_score = df, f"fichier · {path} ({len(df)} lignes)", score

    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        if not df.empty:
            score = _score_journal(df, 0.0)
            if score > best_score:
                best_df, best_src = df, f"URL · {url} ({len(df)} lignes)"
    except Exception:
        if best_df is None:
            raise
    if best_df is None:
        raise SystemExit(f"Journal introuvable : {fichier}")
    return best_df, best_src


def _enrichir(df: pd.DataFrame, segment: str) -> pd.DataFrame:
    df = df.copy()
    df["Segment"] = segment
    df["ResultN"] = df["Result"].apply(_statut_pari)
    df["Type_Pari"] = df["Pari"].apply(_type_pari)
    df["Catégorie"] = df["Segment"] + " · " + df["Type_Pari"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Cote"] = pd.to_numeric(df["Cote"], errors="coerce")
    df["Mise"] = pd.to_numeric(df["Mise"], errors="coerce")
    df["CLV"] = pd.to_numeric(df["CLV_Fermeture"], errors="coerce")
    df["Edge_Pct"] = df["Edge"].apply(_parse_edge) if "Edge" in df.columns else None

    def _pl(row):
        if row["ResultN"] == "GAGNE":
            return float(row["Mise"]) * (float(row["Cote"]) - 1)
        if row["ResultN"] == "PERDU":
            return -float(row["Mise"])
        return 0.0

    df["P&L"] = df.apply(_pl, axis=1)
    return df


def _clv_relevee(df: pd.DataFrame) -> pd.Series:
    """Clôture relevée (CLV_OK). Sans cette colonne (journal 2026) : CLV non nulle."""
    ancien = df["CLV"].notna() & (df["CLV"] != 0)
    if "CLV_OK" not in df.columns:
        return ancien
    ok = df["CLV_OK"].astype(str).str.upper().str.strip()
    return ok.eq("OUI").where(df["CLV_OK"].notna(), ancien)


def _max_dd(profits: pd.Series, capital: float) -> float:
    if profits.empty:
        return 0.0
    bankroll = capital + profits.cumsum()
    peak = bankroll.cummax()
    dd = (peak - bankroll) / peak.replace(0, pd.NA)
    return float(dd.max() * 100) if dd.notna().any() else 0.0


def _p_modele(term: pd.DataFrame) -> pd.Series:
    """Même règle que le dashboard : Edge + 1/cote, P_Modele seulement s'il colle à 0.02."""
    edge = pd.to_numeric(term["Edge_Pct"], errors="coerce")
    cote = pd.to_numeric(term["Cote"], errors="coerce")
    p = (edge / 100.0) + (1.0 / cote)
    if "P_Modele" in term.columns:
        p_journal = pd.to_numeric(term["P_Modele"], errors="coerce")
        proche = p_journal.notna() & ((p_journal - p).abs() <= 0.02)
        p = p.where(~proche, p_journal)
    return p


def _brier(term: pd.DataFrame) -> float | None:
    """Brier = mean (p_model - y)^2 avec p_model = Edge%/100 + 1/Cote."""
    if term.empty or "Edge_Pct" not in term.columns or "Cote" not in term.columns:
        return None
    p = _p_modele(term)
    y = (term["ResultN"] == "GAGNE").astype(float)
    ok = p.between(0.05, 0.95) & term["Cote"].notna() & term["Edge_Pct"].notna()
    if not ok.any():
        return None
    return float(((p[ok] - y[ok]) ** 2).mean())


def _kpi(df: pd.DataFrame) -> dict:
    term = df[df["ResultN"].isin(["GAGNE", "PERDU"])]
    void = df[df["ResultN"] == "VOID"]
    pend = df[df["ResultN"] == "PENDING"]
    pl = term["P&L"].sum() if not term.empty else 0.0
    mise = term["Mise"].sum() if not term.empty else 0.0
    wins = int((term["ResultN"] == "GAGNE").sum())
    n = len(term)
    clv_ok = term[_clv_relevee(term)]
    edge_ok = term[term["Edge_Pct"].notna()]
    brier = _brier(term)
    p_moy = None
    gap_pp = None
    wr_cal_pct = None
    n_cal = 0
    if not term.empty and term["Edge_Pct"].notna().any():
        p = _p_modele(term)
        ok = p.between(0.05, 0.95)
        if ok.any():
            n_cal = int(ok.sum())
            p_moy = float(p[ok].mean())
            wr = float((term.loc[ok, "ResultN"] == "GAGNE").mean())
            wr_cal_pct = wr * 100
            gap_pp = (wr - p_moy) * 100
    return {
        "n_total": len(df),
        "n_term": n,
        "n_void": len(void),
        "n_pending": len(pend),
        "pl": pl,
        "mise": mise,
        "roi_pct": (pl / mise * 100) if mise > 0 else 0.0,
        "wr_pct": (wins / n * 100) if n else 0.0,
        "clv_moy": float(clv_ok["CLV"].mean()) if not clv_ok.empty else None,
        "clv_pos_pct": float((clv_ok["CLV"] > 0).mean() * 100) if not clv_ok.empty else None,
        "n_clv": len(clv_ok),
        "edge_moy": float(edge_ok["Edge_Pct"].mean()) if not edge_ok.empty else None,
        "brier": brier,
        "p_moy": p_moy,
        "gap_pp": gap_pp,
        "wr_cal_pct": wr_cal_pct,
        "n_cal": n_cal,
        "max_dd_pct": _max_dd(term.sort_values("Date")["P&L"], CAPITAL_INITIAL),
        "capital": CAPITAL_INITIAL + pl,
    }


def _bande_edge(e) -> str:
    if e is None or (isinstance(e, float) and pd.isna(e)):
        return "N/A"
    if e < 5:
        return "<5%"
    if e < 7:
        return "5-7%"
    if e < 10:
        return "7-10%"
    return ">=10%"


def _verdict(k: dict) -> str:
    n = k["n_term"]
    roi = k["roi_pct"]
    clv = k["clv_moy"]
    if n < 40:
        return "ATTENDRE (N faible)"
    if clv is not None and clv < 0 and n >= MIN_N_COUPER:
        return "COUPER"
    if clv is not None and clv >= 0 and roi >= 0 and n >= MIN_N_GARDER:
        if clv >= 0.5 and roi >= 2:
            return "AUGMENTER"
        return "GARDER"
    if roi > 0 and (clv is None or abs(clv) < 0.3):
        return "REDUIRE"
    if roi < 0 and (clv is None or clv <= 0):
        return "COUPER" if n >= MIN_N_COUPER else "REDUIRE"
    return "REDUIRE"


def _fmt_kpi(k: dict) -> str:
    clv = f"{k['clv_moy']:+.2f}%" if k["clv_moy"] is not None else "N/A"
    clv_pos = f"{k['clv_pos_pct']:.0f}%" if k["clv_pos_pct"] is not None else "N/A"
    edge = f"{k['edge_moy']:+.2f}%" if k["edge_moy"] is not None else "N/A"
    brier = f"{k['brier']:.4f}" if k.get("brier") is not None else "N/A"
    gap = f"{k['gap_pp']:+.1f}pp" if k.get("gap_pp") is not None else "N/A"
    return (
        f"N={k['n_term']} (void {k['n_void']}, pending {k['n_pending']}) | "
        f"P&L {k['pl']:+.2f} U | ROI {k['roi_pct']:+.2f}% | WR {k['wr_pct']:.1f}% | "
        f"CLV {clv} (pos {clv_pos}, n={k['n_clv']}) | Edge moy {edge} | "
        f"Brier {brier} (gap calibration {gap}) | "
        f"MaxDD {k['max_dd_pct']:.1f}% | Capital {k['capital']:.2f} U"
    )


def backup_csv(src_label: str, df: pd.DataFrame, fichier: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    dest = out_dir / f"{Path(fichier).stem}_backup_{stamp}.csv"
    # Si source locale existe, copie binaire ; sinon dump du DF chargé
    local = ROOT / fichier
    if local.is_file():
        shutil.copy2(local, dest)
    else:
        df.to_csv(dest, index=False)
    return dest


def generer_rapport(df: pd.DataFrame, saison_fin: str, sources: list[str]) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("RAPPORT FIN DE SAISON RÉGULIÈRE MLB")
    lines.append(f"Généré : {datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"Perimetre : Date <= {saison_fin} (playoffs exclus)")
    lines.append(f"Capital initial : {CAPITAL_INITIAL} U")
    for s in sources:
        lines.append(f"Source : {s}")
    lines.append("=" * 72)

    k_all = _kpi(df)
    lines.append("\n## 1. GLOBAL")
    lines.append(_fmt_kpi(k_all))
    if k_all["n_pending"]:
        lines.append(
            f"! {k_all['n_pending']} pari(s) encore PENDING — bilan provisoire."
        )

    lines.append("\n## 2. PAR SEGMENT × MARCHÉ")
    verdicts = []
    for cat, sub in df.groupby("Catégorie", sort=True):
        k = _kpi(sub)
        v = _verdict(k)
        verdicts.append((cat, v, k))
        lines.append(f"\n### {cat} → {v}")
        lines.append(_fmt_kpi(k))

    lines.append("\n## 3. TABLEAU DÉCISION 2027")
    lines.append(
        f"{'Marché':<28} {'Verdict':<18} {'N':>5} {'ROI%':>8} {'CLV%':>8} {'Brier':>8}"
    )
    lines.append("-" * 80)
    for cat, v, k in verdicts:
        clv = f"{k['clv_moy']:+.2f}" if k["clv_moy"] is not None else "N/A"
        brier = f"{k['brier']:.4f}" if k.get("brier") is not None else "N/A"
        lines.append(
            f"{cat:<28} {v:<18} {k['n_term']:>5} {k['roi_pct']:>+8.2f} "
            f"{clv:>8} {brier:>8}"
        )

    lines.append("\n## 3b. BRIER / CALIBRATION (paris W/L)")
    lines.append("Brier = mean (p_modele - y)^2 ; ~0.25 = pile-ou-face ; plus bas = mieux")
    k_all_b = _kpi(df)
    if k_all_b.get("brier") is not None:
        lines.append(
            f"Global : Brier {k_all_b['brier']:.4f} | "
            f"p_moy {k_all_b['p_moy']*100:.1f}% | WR calibration {k_all_b['wr_cal_pct']:.1f}% | "
            f"gap {k_all_b['gap_pp']:+.1f} pp | N calibration={k_all_b['n_cal']}"
        )
    for cat, _v, k in verdicts:
        if k.get("brier") is None:
            continue
        lines.append(
            f"  {cat:<28} Brier {k['brier']:.4f} | "
            f"p_moy {k['p_moy']*100:.1f}% | WR calibration {k['wr_cal_pct']:.1f}% | "
            f"gap {k['gap_pp']:+.1f} pp | N calibration={k['n_cal']}"
        )

    lines.append("\n## 3c. CLV PAR TYPE DE MARCHÉ")
    lines.append(
        f"{'Marché':<28} {'N':>5} {'n_CLV':>6} {'Couv%':>6} "
        f"{'CLV%':>8} {'%CLV+':>7} {'Médiane':>8}"
    )
    lines.append("-" * 72)
    term_clv = df[df["ResultN"].isin(["GAGNE", "PERDU"])].copy()
    for cat, sub in term_clv.groupby("Catégorie", sort=True):
        clv_nz = sub[_clv_relevee(sub)]["CLV"]
        n = len(sub)
        n_clv = len(clv_nz)
        couv = (100.0 * n_clv / n) if n else 0.0
        if n_clv:
            lines.append(
                f"{cat:<28} {n:>5} {n_clv:>6} {couv:>5.0f}% "
                f"{clv_nz.mean():>+7.2f}% {(clv_nz > 0).mean()*100:>6.0f}% "
                f"{clv_nz.median():>+7.2f}%"
            )
        else:
            lines.append(f"{cat:<28} {n:>5} {0:>6} {0:>5}% {'N/A':>8} {'N/A':>7} {'N/A':>8}")

    if "CLV_Novig" in term_clv.columns:
        lines.append("\n## 3c-bis. CLV NO-VIG ET BRIER VS CLÔTURE (clôtures relevées)")
        for cat, sub in term_clv.groupby("Catégorie", sort=True):
            rel = sub[_clv_relevee(sub) & sub["P_Close_Novig"].notna()]
            if rel.empty:
                continue
            y = (rel["ResultN"] == "GAGNE").astype(float)
            lines.append(
                f"  {cat:<28} N={len(rel):4d} | CLV no-vig {rel['CLV_Novig'].mean():+.2f}% | "
                f"Brier modèle {_brier(rel) or float('nan'):.4f} vs close {((rel['P_Close_Novig'] - y) ** 2).mean():.4f}"
            )

    lines.append("\n## 3d. CLV × BANDE D'EDGE (par marché)")
    if not term_clv.empty:
        term_clv = term_clv.copy()
        term_clv["Bande"] = term_clv["Edge_Pct"].apply(_bande_edge)
        for cat, sub_cat in term_clv.groupby("Catégorie", sort=True):
            lines.append(f"  -- {cat}")
            for bande in ["5-7%", "7-10%", ">=10%"]:
                sub = sub_cat[sub_cat["Bande"] == bande]
                if len(sub) < 15:
                    continue
                clv_nz = sub[_clv_relevee(sub)]["CLV"]
                cm = f"{clv_nz.mean():+.2f}%" if len(clv_nz) else "N/A"
                lines.append(
                    f"     {bande:<6} N={len(sub):4d} | n_CLV={len(clv_nz):4d} | CLV={cm}"
                )

    lines.append("\n## 4. BANDES D'EDGE (paris clôturés W/L)")
    term = df[df["ResultN"].isin(["GAGNE", "PERDU"])].copy()
    if not term.empty:
        term["Bande"] = term["Edge_Pct"].apply(_bande_edge)
        for bande in ["<5%", "5-7%", "7-10%", ">=10%", "N/A"]:
            sub = term[term["Bande"] == bande]
            if sub.empty:
                continue
            k = _kpi(sub)
            lines.append(f"  {bande:<6} | {_fmt_kpi(k)}")

    lines.append("\n## 5. PAR MOIS")
    if not term.empty:
        term = term.copy()
        term["Mois"] = term["Date"].dt.to_period("M").astype(str)
        for mois, sub in term.groupby("Mois", sort=True):
            k = _kpi(sub)
            clv_m = f"{k['clv_moy']:+.2f}%" if k["clv_moy"] is not None else "N/A"
            lines.append(
                f"  {mois} | N={k['n_term']:4d} | P&L {k['pl']:+7.2f} | "
                f"ROI {k['roi_pct']:+6.2f}% | CLV {clv_m}"
            )

    lines.append("\n## 6. TRANCHES DE COTES")
    if not term.empty:
        bins = [1.0, 1.50, 1.80, 2.20, 2.60, 99.0]
        labels = ["<1.50", "1.50–1.80", "1.80–2.20", "2.20–2.60", ">2.60"]
        term["Tranche"] = pd.cut(term["Cote"], bins=bins, labels=labels)
        for tr, sub in term.groupby("Tranche", observed=False):
            if sub.empty:
                continue
            k = _kpi(sub)
            lines.append(
                f"  {tr:<10} | N={k['n_term']:4d} | P&L {k['pl']:+7.2f} | "
                f"ROI {k['roi_pct']:+6.2f}%"
            )

    lines.append("\n## 7. RÈGLES APPLIQUÉES")
    lines.append(
        f"- AUGMENTER : CLV>=0.5%, ROI>=2%, N>={MIN_N_GARDER}"
    )
    lines.append(f"- GARDER    : CLV>=0, ROI>=0, N>={MIN_N_GARDER}")
    lines.append("- REDUIRE   : ROI>0 mais CLV~0 / N faible / signal mixte")
    lines.append(f"- COUPER    : CLV<0 (et N>={MIN_N_COUPER}) ou ROI+CLV negatifs")
    lines.append("- Playoffs exclus (Date > saison fin).")
    lines.append("=" * 72)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyse fin de saison MLB")
    parser.add_argument(
        "--fin",
        default=SAISON_FIN_DEFAUT,
        help="Dernier jour régulière inclus (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Sauvegarde datée des CSV dans mlb_saison_backups/",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Fichier rapport (défaut : rapport_mlb_saison_<date>.txt)",
    )
    args = parser.parse_args()
    saison_fin = pd.Timestamp(args.fin)

    df_fg, src_fg = _charger_csv(URL_FG, FICHIER_FG, "MLB_HISTORIQUE_FG")
    df_f5, src_f5 = _charger_csv(URL_F5, FICHIER_F5, "MLB_HISTORIQUE_F5")

    if args.backup:
        bdir = ROOT / "mlb_saison_backups"
        p1 = backup_csv(src_fg, df_fg, FICHIER_FG, bdir)
        p2 = backup_csv(src_f5, df_f5, FICHIER_F5, bdir)
        print(f"💾 Backup FG → {p1}")
        print(f"💾 Backup F5 → {p2}")

    parts = []
    if not df_fg.empty:
        parts.append(_enrichir(df_fg, "Full Game"))
    if not df_f5.empty:
        parts.append(_enrichir(df_f5, "F5"))
    if not parts:
        raise SystemExit("Aucun journal MLB chargé.")

    df = pd.concat(parts, ignore_index=True)
    df = df[df["Date"].notna() & (df["Date"] <= saison_fin)].copy()

    rapport = generer_rapport(df, args.fin, [src_fg, src_f5])
    out = Path(args.out) if args.out else ROOT / f"rapport_mlb_saison_{datetime.now():%Y%m%d}.txt"
    out.write_text(rapport, encoding="utf-8")
    print(rapport)
    print(f"\n📄 Rapport écrit → {out}")


if __name__ == "__main__":
    main()
