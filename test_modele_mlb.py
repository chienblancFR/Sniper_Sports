#!/usr/bin/env python3
"""Contrôles modèle / règlement MLB. Lancer : python test_modele_mlb.py"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pandas as pd  # noqa: F401  — avant les stubs

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

sys.modules.setdefault("statsapi", types.ModuleType("statsapi"))
sys.modules.setdefault("pytz", types.ModuleType("pytz"))

import sniper_mlb_v11_god_mode as bot


def test_ligne_demi_inchangee():
    po, pu = bot._proba_total(8.6, 8.5)
    assert abs((po + pu) - 1.0) < 1e-9
    assert po < pu


def test_ligne_entiere_hors_push():
    po, pu = bot._proba_total(8.6, 8.0)
    assert abs((po + pu) - 1.0) < 1e-9
    # Sans conditionnement, P(over 8) + P(under 8) < 1 à cause du push.
    from scipy.stats import poisson
    brut = (1.0 - float(poisson.cdf(8, 8.6))) + float(poisson.cdf(7, 8.6))
    assert brut < 0.90
    assert po > (1.0 - float(poisson.cdf(8, 8.6)))


def test_f5_incomplet_rembourse():
    bot.statsapi.get = lambda *a, **k: {"liveData": {"linescore": {"innings": [{}, {}, {}, {}]}}}
    g = {"game_id": 1, "home_name": "B", "away_name": "A", "home_score": 3, "away_score": 2}
    assert bot._resultat_ticket(g, "F5 OVER 4.5") == "🔄 REMBOURSÉ"


def test_f5_api_illisible_ne_tranche_pas():
    def _boom(*a, **k):
        raise RuntimeError("api")
    bot.statsapi.get = _boom
    g = {"game_id": 1, "home_name": "B", "away_name": "A", "home_score": 3, "away_score": 2}
    assert bot._resultat_ticket(g, "F5 A") is None


def test_athletics_et_stade_reel():
    from mlb_stades import codes_fangraphs, nom_canonique, stade_du_match, toit_ferme, facteur_meteo

    assert nom_canonique("Oakland Athletics") == "Athletics"
    assert nom_canonique("Athletics") == "Athletics"
    assert "ATH" in codes_fangraphs("Athletics")
    sutter = stade_du_match("Athletics")
    assert sutter["nom"] == "Sutter Health Park"
    assert sutter["park"] == 1.23
    vegas = stade_du_match("Athletics", venue_id=5355)
    assert vegas["nom"] == "Las Vegas Ballpark"
    assert vegas["park"] is None
    yankees = stade_du_match("New York Yankees")
    assert yankees["lat"] and yankees["lon"]
    assert toit_ferme("Roof Closed") is True
    assert toit_ferme("Roof Open") is False
    assert toit_ferme("") is None
    assert facteur_meteo(20, 1, 0, 45) == 1.0


def test_meteo_toit_ferme_sans_appel():
    bot.get_weather_impact  # la fonction existe
    assert bot.get_weather_impact("Texas Rangers", condition_toit="Roof Closed", venue_id=5325) == 1.0
    assert bot.get_weather_impact("Tampa Bay Rays") == 1.0
    assert bot.get_weather_impact("Arizona Diamondbacks", condition_toit=None, venue_id=15) == 1.0


def test_pitching_vide_ne_plante_pas():
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        Path(d, "pitching_data.json").write_text("[]", encoding="utf-8")
        bot.statsapi.schedule = lambda **k: []
        bot.statsapi.get = lambda *a, **k: {}
        bot.update_results = lambda: None
        bot._regler_skips_mlb = lambda: None
        bot._regler_evaluations_mlb = lambda: None
        bot.display_dashboard = lambda: None
        ancien = os.getcwd()
        os.chdir(d)
        try:
            bot.run_v21_god_mode()
        finally:
            os.chdir(ancien)


def test_f5_cinq_manches():
    innings = [
        {"away": {"runs": 1}, "home": {"runs": 0}},
        {"away": {"runs": 0}, "home": {"runs": 0}},
        {"away": {"runs": 0}, "home": {"runs": 2}},
        {"away": {"runs": 0}, "home": {"runs": 0}},
        {"away": {"runs": 0}, "home": {"runs": 1}},
    ]
    bot.statsapi.get = lambda *a, **k: {"liveData": {"linescore": {"innings": innings}}}
    g = {"game_id": 1, "home_name": "B", "away_name": "A", "home_score": 5, "away_score": 2}
    assert bot._resultat_ticket(g, "F5 OVER 4.5") == "❌ PERDU"
    assert bot._resultat_ticket(g, "F5 B") == "✅ GAGNÉ"
    assert bot._resultat_ticket(g, "F5 A") == "❌ PERDU"


if __name__ == "__main__":
    test_ligne_demi_inchangee()
    test_ligne_entiere_hors_push()
    test_f5_incomplet_rembourse()
    test_f5_api_illisible_ne_tranche_pas()
    test_f5_cinq_manches()
    test_athletics_et_stade_reel()
    test_meteo_toit_ferme_sans_appel()
    test_pitching_vide_ne_plante_pas()
    print("8/8 tests OK")
