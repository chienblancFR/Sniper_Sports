"""Gardes CLV NBA : plausibilité + gel statut (modèle NHL) + cohérence ML↔spread."""
from datetime import datetime, timedelta, timezone
from unittest import mock

import nba_sniper as sniper


def test_plausible_ok():
    assert sniper._cote_clv_plausible_nba(1.90, 1.95)
    assert sniper._cote_clv_plausible_nba(2.87, 3.50)


def test_plausible_rejette_blowout():
    assert not sniper._cote_clv_plausible_nba(3.01, 1.25)
    assert not sniper._cote_clv_plausible_nba(4.85, 10.9)
    assert not sniper._cote_clv_plausible_nba(2.65, 1.18)


def test_plausible_ml_plus_strict():
    assert sniper._cote_clv_plausible_nba(2.56, 1.76, max_dev_rel=0.35)
    assert not sniper._cote_clv_plausible_nba(2.56, 1.76, type_pari="Victoire PHI")
    assert sniper._cote_clv_plausible_nba(1.92, 1.92, type_pari="PHI +4.5")


def test_match_deja_tippe():
    tip = datetime.now(timezone.utc) - timedelta(minutes=5)
    assert sniper._match_deja_tippe_nba("OKC", "IND", tip_utc=tip) is True
    tip_futur = datetime.now(timezone.utc) + timedelta(hours=2)
    assert sniper._match_deja_tippe_nba("OKC", "IND", tip_utc=tip_futur) is False
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=None):
        assert sniper._match_deja_tippe_nba("OKC", "IND") is False  # sans tip → pas figé


def test_match_clv_fige_etat_live():
    tip_futur = datetime.now(timezone.utc) + timedelta(hours=1)
    idx = {"by_id": {"0022500123": "LIVE"}, "by_teams": {}}
    assert sniper._match_clv_fige_nba(
        "PHI", "CLE", game_id="0022500123", tip_utc=tip_futur, etats_index=idx,
    ) is True
    idx_pre = {"by_id": {"0022500123": "PRE"}, "by_teams": {}}
    assert sniper._match_clv_fige_nba(
        "PHI", "CLE", game_id="0022500123", tip_utc=tip_futur, etats_index=idx_pre,
    ) is False


def test_ml_coherent_avec_spread():
    cotes_bad = {
        "cote_1": 2.10, "cote_2": 1.76,
        "spreads": {-4.5: {"home": 1.91, "away": 1.91}},
    }
    assert not sniper._ml_coherent_avec_spread_nba(cotes_bad, "Victoire PHI", "CLE", "PHI")
    cotes_ok = {
        "cote_1": 1.55, "cote_2": 2.56,
        "spreads": {-4.5: {"home": 1.91, "away": 1.91}},
    }
    assert sniper._ml_coherent_avec_spread_nba(cotes_ok, "Victoire PHI", "CLE", "PHI")
    assert sniper._ml_coherent_avec_spread_nba(cotes_ok, "PHI +4.5", "CLE", "PHI")


def test_extraire_meta_trouve():
    cotes = {"cote_1": 1.5, "cote_2": 2.8, "spreads": {}, "totals": {}}
    with mock.patch.object(sniper, "get_odds_for_match_nba", return_value=cotes):
        val, meta = sniper._extraire_cote_clv_nba(
            "OKC", "IND", "Victoire OKC", "2.0", retourner_meta=True,
        )
        assert val == "1.5" and meta["trouve"] is True
        val2, meta2 = sniper._extraire_cote_clv_nba(
            "OKC", "IND", "Victoire XYZ", "2.0", retourner_meta=True,
        )
        assert meta2["trouve"] is False and val2 == "2.0"


def test_normaliser_etat_scoreboard():
    assert sniper._normaliser_etat_scoreboard_nba(1, "7:00 pm ET") == "PRE"
    assert sniper._normaliser_etat_scoreboard_nba(2, "Q2 4:12") == "LIVE"
    assert sniper._normaliser_etat_scoreboard_nba(3, "Final") == "OFF"


def test_kelly_push_renorme():
    # Sans push : p=0.55 @ 2.0 → edge 5 %
    inv = sniper.calculate_kelly_nba(0.55, 2.0, bankroll=1000, marche="ML")
    assert inv and inv["edge"] == 5.0
    # Avec push mass : p_win=0.45, p_lose=0.45 → p_eff=0.5 → edge 0 → rejeté
    assert sniper.calculate_kelly_nba(0.45, 2.0, bankroll=1000, marche="SPREAD", p_lose=0.45) is None
    # p_win=0.55, p_lose=0.35 → p_eff≈0.611 @ 2.0 → edge > ML sans push
    inv2 = sniper.calculate_kelly_nba(0.55, 2.0, bankroll=1000, marche="ML", p_lose=0.35)
    assert inv2 and inv2["edge"] > inv["edge"]


def test_filtrer_scan_exclut_post_tip():
    now = datetime.now(timezone.utc)
    matchs = [
        {"domicile": "PHI", "exterieur": "CLE", "date_utc": (now - timedelta(hours=1)).isoformat(),
         "game_status": 1, "statut": "Scheduled"},
        {"domicile": "BOS", "exterieur": "NYK", "date_utc": (now + timedelta(hours=2)).isoformat(),
         "game_status": 1, "statut": "Scheduled"},
        {"domicile": "LAL", "exterieur": "GSW", "date_utc": (now + timedelta(hours=1)).isoformat(),
         "game_status": 2, "statut": "Q1"},
    ]
    out = sniper._filtrer_matchs_fenetre_scan(matchs, maintenant=now)
    assert len(out) == 1 and out[0]["domicile"] == "BOS"


if __name__ == "__main__":
    tests = [
        test_plausible_ok,
        test_plausible_rejette_blowout,
        test_plausible_ml_plus_strict,
        test_match_deja_tippe,
        test_match_clv_fige_etat_live,
        test_ml_coherent_avec_spread,
        test_extraire_meta_trouve,
        test_normaliser_etat_scoreboard,
        test_kelly_push_renorme,
        test_filtrer_scan_exclut_post_tip,
    ]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"{len(tests)} tests CLV guard NBA OK")
