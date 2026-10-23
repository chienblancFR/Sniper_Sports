"""Gardes CLV NBA : plausibilité + gel statut (modèle NHL) + cohérence ML↔spread."""
from datetime import datetime, timedelta, timezone
from unittest import mock

import nba_sniper as sniper


def test_plausible_ok():
    assert sniper._cote_clv_plausible_nba(1.90, 1.95)
    assert sniper._cote_clv_plausible_nba(2.87, 3.50)  # ~22 % < 35 %


def test_plausible_rejette_blowout():
    assert not sniper._cote_clv_plausible_nba(3.01, 1.25)  # +140 % CLV affiché
    assert not sniper._cote_clv_plausible_nba(4.85, 10.9)
    assert not sniper._cote_clv_plausible_nba(3.07, 5.24)
    assert not sniper._cote_clv_plausible_nba(2.65, 1.18)  # LAC live
    assert not sniper._cote_clv_plausible_nba(2.31, 7.05)  # DAL live


def test_plausible_ml_plus_strict():
    # 2.56 → 1.76 ≈ 31 % : passe seuil général 35 %, échoue seuil ML 20 %
    assert sniper._cote_clv_plausible_nba(2.56, 1.76, max_dev_rel=0.35)
    assert not sniper._cote_clv_plausible_nba(2.56, 1.76, type_pari="Victoire PHI")
    assert sniper._cote_clv_plausible_nba(1.92, 1.92, type_pari="PHI +4.5")


def test_match_deja_tippe():
    tip = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    cotes = {"commence_time": tip, "cote_1": 1.5, "cote_2": 2.5}
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=cotes):
        assert sniper._match_deja_tippe_nba("OKC", "IND") is True

    tip_futur = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    cotes2 = {"commence_time": tip_futur}
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=cotes2):
        assert sniper._match_deja_tippe_nba("OKC", "IND") is False


def test_match_clv_fige_etat_live():
    """Gel dès LIVE (scoreboard) même si tip horloge encore futur — modèle NHL."""
    tip_futur = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    cotes = {"commence_time": tip_futur}
    idx = {"by_id": {"0022500123": "LIVE"}, "by_teams": {}}
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=cotes):
        assert sniper._match_clv_fige_nba(
            "PHI", "CLE", game_id="0022500123", etats_index=idx,
        ) is True
        idx_pre = {"by_id": {"0022500123": "PRE"}, "by_teams": {}}
        assert sniper._match_clv_fige_nba(
            "PHI", "CLE", game_id="0022500123", etats_index=idx_pre,
        ) is False


def test_ml_coherent_avec_spread():
    # PHI favori ML + CLE -4.5 (PHI outsider spread) → incohérent
    cotes_bad = {
        "cote_1": 2.10, "cote_2": 1.76,
        "spreads": {-4.5: {"home": 1.91, "away": 1.91}},
    }
    assert not sniper._ml_coherent_avec_spread_nba(
        cotes_bad, "Victoire PHI", "CLE", "PHI",
    )
    # PHI outsider ML + CLE -4.5 → cohérent
    cotes_ok = {
        "cote_1": 1.55, "cote_2": 2.56,
        "spreads": {-4.5: {"home": 1.91, "away": 1.91}},
    }
    assert sniper._ml_coherent_avec_spread_nba(
        cotes_ok, "Victoire PHI", "CLE", "PHI",
    )
    assert sniper._ml_coherent_avec_spread_nba(
        cotes_ok, "PHI +4.5", "CLE", "PHI",
    )


def test_extraire_ml_exact():
    cotes = {"cote_1": 1.5, "cote_2": 2.8, "spreads": {}, "totals": {}}
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=cotes):
        assert sniper._extraire_cote_clv_nba("OKC", "IND", "Victoire OKC", "2.0") == "1.5"
        assert sniper._extraire_cote_clv_nba("OKC", "IND", "Victoire IND", "2.0") == "2.8"


def test_normaliser_etat_scoreboard():
    assert sniper._normaliser_etat_scoreboard_nba(1, "7:00 pm ET") == "PRE"
    assert sniper._normaliser_etat_scoreboard_nba(2, "Q2 4:12") == "LIVE"
    assert sniper._normaliser_etat_scoreboard_nba(3, "Final") == "OFF"


if __name__ == "__main__":
    for t in (
        test_plausible_ok,
        test_plausible_rejette_blowout,
        test_plausible_ml_plus_strict,
        test_match_deja_tippe,
        test_match_clv_fige_etat_live,
        test_ml_coherent_avec_spread,
        test_extraire_ml_exact,
        test_normaliser_etat_scoreboard,
    ):
        t()
        print(f"OK  {t.__name__}")
    print(f"{8} tests CLV guard NBA OK")
