"""Tests fiche projection NBA."""
from __future__ import annotations

import sys

from nba_fiche import construire_fiche_nba, histogramme_normal


def _probas(mu_h=110.0, mu_a=111.2, sig=12.5, rho=0.32):
    return {
        "mu_home": mu_h,
        "mu_away": mu_a,
        "sigma_home": sig,
        "sigma_away": sig,
        "rho": rho,
    }


def test_score_et_ecart():
    f = construire_fiche_nba(home="DET", away="OKC", probas=_probas())
    assert f["score_away"] == 111
    assert f["score_home"] == 110
    assert abs(f["marge_ext"] - 1.2) < 1e-9
    assert f["p_away"] > f["p_home"]
    assert 0.20 < f["p_ecart_5"] < 0.40


def test_zone_centrale_proche_80():
    f = construire_fiche_nba(home="DET", away="OKC", probas=_probas())
    assert 0.79 <= f["zone_marge"][2] <= 0.81
    assert 0.79 <= f["zone_total"][2] <= 0.81
    assert f["sd_marge"] > 14
    assert f["sd_total"] > f["sd_marge"]


def test_histogramme_masse():
    bins = histogramme_normal(1.2, 14.5, pas=2.0)
    masse = sum(b["pct"] for b in bins) / 100.0
    assert 0.98 <= masse <= 1.001


def test_lignes_marche():
    f = construire_fiche_nba(
        home="DET", away="OKC", probas=_probas(),
        ligne_spread=1.5, ligne_total=220.5,
    )
    assert f["p_cover_home"] is not None and f["p_cover_away"] is not None
    assert abs(f["p_cover_home"] + f["p_cover_away"] - 1.0) < 1e-6
    assert f["p_over"] is not None and f["p_under"] is not None
    assert abs(f["p_over"] + f["p_under"] - 1.0) < 1e-6


def main():
    tests = [
        test_score_et_ecart,
        test_zone_centrale_proche_80,
        test_histogramme_masse,
        test_lignes_marche,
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
    print(f"\n{len(tests)} tests fiche NBA OK")


if __name__ == "__main__":
    main()
