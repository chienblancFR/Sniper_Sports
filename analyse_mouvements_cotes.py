"""
Analyse des mouvements de cotes Pinnacle par ligue × timing (table odds_snapshots du bot foot).

Pour chaque match terminé (KO passé) et chaque marché (spreads, totals) :
  - série de la proba no-vig de la sélection de référence (domicile AH, Over totals),
    reconstruite à chaque snapshot quand les deux côtés sont sur la même ligne ;
  - ouverture = 1re observation, clôture = dernière observation avant KO.

Rapport par ligue × tranche (ouverture, >72h, 48-72, 24-48, 6-24, 1-6, <1h) :
  - distance moyenne à la clôture |p − p_close| (même ligne que la clôture) ;
  - part du mouvement ouverture→clôture déjà faite ;
  - changements de cote par match dans la tranche (volatilité) ;
  - fréquence des changements de ligne sur la vie du match.

Usage :
  python analyse_mouvements_cotes.py [--db sniper_data.db] [--out rapport_mouvements_cotes.txt]
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

TRANCHES = [
    (72.0, 1e9, ">72h"),
    (48.0, 72.0, "48-72h"),
    (24.0, 48.0, "24-48h"),
    (6.0, 24.0, "6-24h"),
    (1.0, 6.0, "1-6h"),
    (0.0, 1.0, "<1h"),
]
ORDRE = ["ouverture"] + [t[2] for t in TRANCHES]


def tranche(h: float) -> str:
    for lo, hi, lab in TRANCHES:
        if lo <= h < hi:
            return lab
    return "<1h"


def charger(db: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        ev = pd.read_sql("SELECT * FROM odds_events", con)
        sn = pd.read_sql("SELECT * FROM odds_snapshots ORDER BY event_id, market, ts", con)
    finally:
        con.close()
    return ev, sn


def _p_novig(p1: float, p2: float) -> float:
    a, b = 1.0 / p1, 1.0 / p2
    return a / (a + b)


def series_novig(ev: pd.DataFrame, sn: pd.DataFrame) -> pd.DataFrame:
    """1 ligne par (event, market, snapshot cohérent) : ts, hko, ligne_ref, p_nv_ref."""
    homes = dict(zip(ev["event_id"], ev["home"]))
    out = []
    for (eid, mk), g in sn.groupby(["event_id", "market"], sort=False):
        etat: dict[str, tuple[float, float]] = {}
        ref = homes.get(eid) if mk == "spreads" else "Over"
        for ts, gg in g.groupby("ts", sort=True):
            for r in gg.itertuples():
                etat[r.selection] = (float(r.line), float(r.price))
            if ref not in etat:
                continue
            l_ref, c_ref = etat[ref]
            autre = next(
                (v for k, v in etat.items() if k != ref and (
                    abs(v[0] + l_ref) < 0.01 if mk == "spreads" else abs(v[0] - l_ref) < 0.01
                )),
                None,
            )
            if autre is None:
                continue
            out.append({
                "event_id": eid, "market": mk, "ts": ts,
                "hko": float(gg["heures_avant_ko"].iloc[0]),
                "ligne": l_ref, "p_nv": _p_novig(c_ref, autre[1]),
            })
    return pd.DataFrame(out)


def analyser(ev: pd.DataFrame, sn: pd.DataFrame) -> pd.DataFrame:
    now = datetime.now(timezone.utc).isoformat()
    finis = set(ev.loc[ev["kickoff"] < now, "event_id"])
    sn = sn[sn["event_id"].isin(finis)]
    if sn.empty:
        return pd.DataFrame()
    s = series_novig(ev, sn)
    if s.empty:
        return pd.DataFrame()
    ligues = dict(zip(ev["event_id"], ev["ligue"]))
    lignes = []
    for (eid, mk), g in s.groupby(["event_id", "market"], sort=False):
        g = g.sort_values("ts")
        close = g.iloc[-1]
        open_ = g.iloc[0]
        mv_total = close["p_nv"] - open_["p_nv"] if np.isclose(open_["ligne"], close["ligne"]) else np.nan
        n_lignes = int(g["ligne"].round(2).nunique())
        base = {
            "event_id": eid, "ligue": ligues.get(eid, "?"), "market": mk,
            "chg_ligne": int(n_lignes > 1), "mv_total": mv_total,
        }
        lignes.append({**base, "tranche": "ouverture",
                       "dist_close": abs(open_["p_nv"] - close["p_nv"]) if np.isclose(open_["ligne"], close["ligne"]) else np.nan,
                       "part_faite": 0.0, "n_chg": 0})
        g = g.assign(tr=g["hko"].map(tranche))
        for tr, gt in g.groupby("tr"):
            debut = gt.iloc[0]
            m_ok = np.isclose(debut["ligne"], close["ligne"])
            dist = abs(debut["p_nv"] - close["p_nv"]) if m_ok else np.nan
            part = np.nan
            if m_ok and not np.isnan(mv_total) and abs(mv_total) > 1e-4:
                part = (debut["p_nv"] - open_["p_nv"]) / mv_total
            lignes.append({**base, "tranche": tr, "dist_close": dist,
                           "part_faite": part, "n_chg": len(gt)})
    return pd.DataFrame(lignes)


def rapport(df: pd.DataFrame) -> str:
    if df.empty:
        return "Aucun match terminé avec snapshots Pinnacle — laisser tourner le bot (FOOT_SNAPSHOTS_ACTIF=true)."
    out = []
    n_ev = df["event_id"].nunique()
    out.append(f"MOUVEMENTS PINNACLE — {n_ev} matchs terminés, {df['ligue'].nunique()} ligues")
    out.append("dist_close = |p_novig − p_novig clôture| en points de proba (même ligne) ; "
               "part_faite = part du mouvement ouverture→clôture déjà réalisée ; "
               "n_chg = changements de cote par match dans la tranche")
    for mk in ("spreads", "totals"):
        d = df[df["market"] == mk]
        if d.empty:
            continue
        out.append("")
        out.append(f"=== {mk.upper()} ===")
        glob = d.groupby("tranche").agg(
            n=("event_id", "nunique"), dist_close=("dist_close", "mean"),
            part_faite=("part_faite", "median"), n_chg=("n_chg", "mean"),
        ).reindex(ORDRE).dropna(how="all")
        out.append("Toutes ligues :")
        out.append(glob.to_string(float_format=lambda x: f"{x:.3f}"))
        par_l = d[d["tranche"] == "ouverture"].groupby("ligue").agg(
            n=("event_id", "nunique"),
            mv_abs=("mv_total", lambda x: float(np.nanmean(np.abs(x))) if x.notna().any() else np.nan),
            chg_ligne=("chg_ligne", "mean"),
        ).sort_values("mv_abs", ascending=False)
        out.append("")
        out.append("Par ligue (mv_abs = |Δp| ouverture→clôture moyen ; chg_ligne = % matchs avec changement de ligne) :")
        out.append(par_l.to_string(float_format=lambda x: f"{x:.3f}"))
        piv = d.pivot_table(index="ligue", columns="tranche", values="dist_close", aggfunc="mean")
        piv = piv.reindex(columns=[c for c in ORDRE if c in piv.columns])
        out.append("")
        out.append("Distance à la clôture par ligue × tranche :")
        out.append(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="sniper_data.db")
    ap.add_argument("--out", default="rapport_mouvements_cotes.txt")
    ap.add_argument("--csv", default="", help="export détaillé optionnel")
    a = ap.parse_args()
    ev, sn = charger(a.db)
    print(f"{len(ev)} events, {len(sn)} snapshots")
    df = analyser(ev, sn)
    txt = rapport(df)
    print(txt)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    if a.csv and not df.empty:
        df.to_csv(a.csv, index=False)
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
