"""
Test normalisation Dixon-Coles (foot_model_core.normaliser_dc).

1. Invariance : la reparamétrisation ne change aucun λ.
2. Calage : sur backtest_data.db (lecture seule), λ moyens DC ≈ buts observés
   domicile / extérieur sur les matchs d'estimation (écart < 8 %).

Usage : python test_dc_normalisation.py
"""
import asyncio
import sqlite3
import sys

import aiosqlite
import numpy as np

import foot_model_core as fmc

DB = "backtest_data.db"
LIGUES = {39: "Premier League", 78: "Bundesliga", 61: "Ligue 1", 140: "La Liga"}
SAISON, AVANT = 2024, "2025-03-01"
TOL = 0.08


def test_invariance() -> None:
    rng = np.random.default_rng(0)
    la, ld, lg = rng.normal(0, 0.3, 10), rng.normal(0.2, 0.3, 10), 0.25
    na, nd, gamma = fmc.normaliser_dc(la, ld, lg)
    for h in range(10):
        for a in range(10):
            if h == a:
                continue
            assert abs(np.exp(la[h] + ld[a] + lg) - np.exp(na[h] + nd[a]) * gamma) < 1e-9
            assert abs(np.exp(la[a] + ld[h]) - np.exp(na[a] + nd[h])) < 1e-9
    assert abs(float(np.mean(nd))) < 1e-12
    print("OK invariance normaliser_dc")


async def test_calage() -> bool:
    import backtest_football as bt

    ok = True
    async with aiosqlite.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        for lid, nom in LIGUES.items():
            dc = await bt.estimer_parametres_dc_bt(conn, lid, SAISON, AVANT, 1.5, 1.2)
            if not dc:
                print(f"SKIP {nom} : DC indisponible")
                continue
            async with conn.execute(
                "SELECT home_id, away_id, gh, ga FROM bt_fixtures "
                "WHERE ligue_id=? AND saison=? AND date_utc < ? AND gh IS NOT NULL",
                (lid, SAISON, AVANT),
            ) as cur:
                rows = await cur.fetchall()
            lh, la = fmc.lambdas_moyens_dc(dc, [(r[0], r[1]) for r in rows])
            oh = float(np.mean([r[2] for r in rows]))
            oa = float(np.mean([r[3] for r in rows]))
            eh, ea = lh / oh - 1, la / oa - 1
            statut = "OK" if abs(eh) < TOL and abs(ea) < TOL else "ECHEC"
            ok &= statut == "OK"
            print(f"{statut} {nom:15s} λ_dom {lh:.2f}/{oh:.2f} ({eh:+.1%})  "
                  f"λ_ext {la:.2f}/{oa:.2f} ({ea:+.1%})  ρ={dc['rho']:.3f}")
    return ok


if __name__ == "__main__":
    test_invariance()
    try:
        sqlite3.connect(f"file:{DB}?mode=ro", uri=True).execute("SELECT 1 FROM bt_fixtures LIMIT 1")
    except sqlite3.Error:
        print(f"SKIP calage : {DB} absent")
        sys.exit(0)
    sys.exit(0 if asyncio.run(test_calage()) else 1)
