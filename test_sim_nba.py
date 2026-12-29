"""Tests Monte Carlo NBA."""
from __future__ import annotations

import sys

from nba_sim import erreur_type, numpy_disponible, simuler_match_nba


def test_numpy():
    assert numpy_disponible()


def test_scores_entiers_sans_nul():
    sim = simuler_match_nba(112.0, 110.0, 12.0, 12.0, 0.3, n=8000, seed_key="t1")
    assert sim["n"] == 8000
    assert abs(sim["p_home"] + sim["p_away"] - 1.0) < 1e-9
    assert sim["p_home"] > 0.5
    assert 0.0 < sim["p_prolongation"] < 0.15
    assert sim["se_home"] == round(erreur_type(sim["p_home"], 8000), 4)


def test_reproductible():
    a = simuler_match_nba(108.0, 111.0, 12.5, 12.5, 0.25, n=5000, seed_key="same")
    b = simuler_match_nba(108.0, 111.0, 12.5, 12.5, 0.25, n=5000, seed_key="same")
    assert a["p_home"] == b["p_home"]
    assert a["total_moy"] == b["total_moy"]


def test_push_ligne_entiere():
    sim = simuler_match_nba(
        110.0, 110.0, 12.0, 12.0, 0.3, n=20000, seed_key="push",
        lignes_spread=[-3.0], lignes_total=[220.0],
    )
    assert sim["spread"][-3.0]["push"] > 0.01
    assert sim["total"][220.0]["push"] > 0.005
    s = sim["spread"][-3.0]
    assert abs(s["domicile"] + s["push"] + s["exterieur"] - 1.0) < 1e-3


def test_convergence_vers_favori():
    sim = simuler_match_nba(118.0, 104.0, 12.0, 12.0, 0.3, n=30000, seed_key="fav")
    assert sim["p_home"] > 0.75
    assert sim["se_home"] < 0.01


def main():
    tests = [
        test_numpy,
        test_scores_entiers_sans_nul,
        test_reproductible,
        test_push_ligne_entiere,
        test_convergence_vers_favori,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}", file=sys.stderr)
    if failed:
        raise SystemExit(1)
    print(f"\n{len(tests)} tests simulation NBA OK")


if __name__ == "__main__":
    main()
