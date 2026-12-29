"""Tests refonte modèle NBA : gardes, absences v2, edge, B2B dates, sigma."""
from __future__ import annotations

import sys

import nba_sniper as nba


def test_defaults_paper_guards():
    assert nba.NBA_DRY_RUN is True
    assert "ML" not in nba.NBA_MARCHES_ACTIFS
    assert "SPREAD" in nba.NBA_MARCHES_ACTIFS
    assert "TOTAL" in nba.NBA_MARCHES_ACTIFS
    assert nba.NBA_EDGE_MAX == 0.18
    assert nba.NBA_MODEL_TRUST_MAX == 0.40
    assert nba.NBA_TOUS_CANDIDATS_ACTIF is False
    assert nba.NBA_STAR_IMPACT_SCALE == 0.35
    assert nba.NBA_ABSENCE_OPP_SHARE == 0.70


def test_absences_v2_total_haircut():
    old_actif = nba.NBA_ABSENCES_ACTIF
    nba.NBA_ABSENCES_ACTIF = True
    try:
        stats = {"star": {"min": 36.0, "pts": 28.0}}
        # inject via calculer with fake names already normalized? use internal helper path
        d_h, d_a, detail = nba.calculer_impact_absences_nba(
            "BOS", "NYK",
            {"BOS": [("Star", 1.0, "Out")], "NYK": []},
            player_stats={"star": {"min": 36.0, "pts": 28.0}},
        )
        # scale 0.35 * (36/48)*(28-8) = 0.35 * 15 = 5.25
        assert d_h < 0
        assert d_a > 0
        # total drop = impact * (1 - opp_share) ≈ 5.25 * 0.30 ≈ 1.57
        delta_total = d_h + d_a
        assert delta_total < 0
        assert abs(delta_total) < 3.0
        assert "BOS:Star" in detail
    finally:
        nba.NBA_ABSENCES_ACTIF = old_actif


def test_edge_max_and_novig():
    # 5% vs 2.0 sans cote opposée : fallback 1/cote, sous le cap
    inv = nba.calculate_kelly_nba(0.58, 2.0, bankroll=1000, marche="SPREAD", gp_moyen=25)
    assert inv and inv["edge"] == 8.0
    # edge énorme → rejeté par EDGE_MAX
    assert nba.calculate_kelly_nba(0.90, 2.0, bankroll=1000, marche="SPREAD", gp_moyen=25) is None
    # no-vig : 1.91/1.91 → p_mkt=0.5 ; p=0.58 → edge 8%
    inv2 = nba.calculate_kelly_nba(
        0.58, 1.91, bankroll=1000, marche="SPREAD", cote_opposee=1.91, gp_moyen=25,
    )
    assert inv2 and inv2["edge"] > 7.0


def test_b2b_dates_utc():
    games = [{"date": "2026-12-21", "game_id": "1"}]
    is_b2b, rest = nba._contexte_repos_equipe(games, "2026-12-22")
    assert is_b2b is True
    assert rest == 1
    is_b2b2, rest2 = nba._contexte_repos_equipe(games, "2026-12-23")
    assert is_b2b2 is False
    assert rest2 == 2


def test_b2b_depuis_schedule():
    old = nba._lire_schedule_disque_nba

    def fake(season_year=None):
        if season_year not in (None, nba.NBA_SEASON, 2027):
            return []
        return [
            {"date_utc": "2026-12-28T01:00:00Z", "domicile": "GSW", "exterieur": "MIN"},
            {"date_utc": "2026-12-29T02:00:00Z", "domicile": "PHX", "exterieur": "GSW"},
        ]

    nba._lire_schedule_disque_nba = fake
    try:
        is_b2b, rest = nba._contexte_repos_schedule_nba("GSW", "2026-12-29")
        assert is_b2b is True
        assert rest == 1
        assert nba._contexte_repos_schedule_nba("PHX", "2026-12-29") is None
    finally:
        nba._lire_schedule_disque_nba = old


def test_sigma_uncertainty_widens():
    probas = {
        "mu_home": 110.0, "mu_away": 108.0,
        "sigma_home": 13.0, "sigma_away": 13.0, "rho": 0.10,
        "spread": {}, "total": {},
        "moneyline": {"domicile": 0.55, "exterieur": 0.45},
        "rating_home": {"gp": 2}, "rating_away": {"gp": 2},
    }
    old = nba.NBA_SIGMA_UNCERTAINTY_ACTIF
    nba.NBA_SIGMA_UNCERTAINTY_ACTIF = True
    try:
        out = nba.elargir_sigma_incertitude_nba(probas, gp_moyen=2.0, abs_pts=0.0)
        assert out["sigma_home"] > probas["sigma_home"]
        # Plancher sd_diff live
        p = nba.calculer_probabilites_match_nba("BOS", "NYK", "2026-12-15")
        sd = nba._sigma_diff(p["sigma_home"], p["sigma_away"], p["rho"])
        if nba.NBA_SD_DIFF_MIN > 0:
            assert sd + 1e-6 >= nba.NBA_SD_DIFF_MIN
    finally:
        nba.NBA_SIGMA_UNCERTAINTY_ACTIF = old


def test_platt_identity_sans_fichier():
    old = nba._platt_cache_nba
    nba._platt_cache_nba = {}
    try:
        probas = {
            "moneyline": {"domicile": 0.61, "exterieur": 0.39},
            "spread": {}, "total": {},
        }
        out = nba.calibrer_probabilites_platt_nba(probas)
        assert abs(out["moneyline"]["domicile"] - 0.61) < 1e-9
        nba._platt_cache_nba = {"ML": {"a": 0.0, "b": -0.1}}
        out2 = nba.calibrer_probabilites_platt_nba(probas)
        assert abs(out2["moneyline"]["domicile"] - 0.61) < 1e-9
    finally:
        nba._platt_cache_nba = old


def test_ml_jamais_candidat_meme_si_env_le_liste():
    old_marches = set(nba.NBA_MARCHES_ACTIFS)
    nba.NBA_MARCHES_ACTIFS = {"ML", "SPREAD", "TOTAL"}
    try:
        cands = nba._construire_candidats_pari_nba(
            {"home": "BOS", "away": "NYK"},
            {
                "delta_total_absences": 0.0,
                "moneyline": {"domicile": 0.72, "exterieur": 0.28},
                "spread": {-4.5: {"domicile": 0.58, "exterieur": 0.42, "push": 0.0}},
                "total": {220.5: {"over": 0.55, "under": 0.45, "push": 0.0}},
            },
            {
                "cote_1": 1.45,
                "cote_2": 2.80,
                "spreads": {-4.5: {"home": 1.91, "away": 1.91}},
                "totals": {220.5: {"over": 1.91, "under": 1.91}},
            },
            bankroll=1000,
        )
        assert all(c.get("marche") != "ML" for c in cands), cands
        assert all(not str(c.get("type") or "").startswith("Victoire") for c in cands), cands
    finally:
        nba.NBA_MARCHES_ACTIFS = old_marches


def test_total_skip_si_absences_lourdes():
    old_skip = nba.NBA_TOTAL_SKIP_ABS_PTS
    old_marches = set(nba.NBA_MARCHES_ACTIFS)
    nba.NBA_TOTAL_SKIP_ABS_PTS = 3.0
    nba.NBA_MARCHES_ACTIFS = {"TOTAL"}
    try:
        cands = nba._construire_candidats_pari_nba(
            {"home": "BOS", "away": "NYK"},
            {
                "delta_total_absences": -4.5,
                "total": {220.5: {"over": 0.62, "under": 0.38, "push": 0.0}},
                "moneyline": {"domicile": 0.5, "exterieur": 0.5},
                "spread": {},
            },
            {"totals": {220.5: {"over": 1.91, "under": 1.91}}},
            bankroll=1000,
        )
        assert cands == []
    finally:
        nba.NBA_TOTAL_SKIP_ABS_PTS = old_skip
        nba.NBA_MARCHES_ACTIFS = old_marches


def main():
    tests = [
        test_defaults_paper_guards,
        test_absences_v2_total_haircut,
        test_edge_max_and_novig,
        test_b2b_dates_utc,
        test_b2b_depuis_schedule,
        test_sigma_uncertainty_widens,
        test_platt_identity_sans_fichier,
        test_ml_jamais_candidat_meme_si_env_le_liste,
        test_total_skip_si_absences_lourdes,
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
    print(f"\n{len(tests)} tests refonte NBA OK")


if __name__ == "__main__":
    main()
