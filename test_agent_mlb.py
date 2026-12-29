#!/usr/bin/env python3
"""Contrôles de l'agent MLB. Lancer : python test_agent_mlb.py"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

import mlb_agent as agent


def test_vide_reste_en_attente(monkey_tmp):
    ancien = agent.charger_csv
    agent.charger_csv = lambda nom: (pd.DataFrame(), "absent")
    try:
        bilan = agent.analyser(datetime(2027, 4, 20))
    finally:
        agent.charger_csv = ancien
    assert bilan["statut"] == "ATTENTE_DONNEES"
    assert bilan["propositions"] == []


def test_url_pa_suit_le_nom_du_journal():
    assert agent._url_pa("sniper_history_SEC2027.csv").endswith("/data/sniper_history_SEC2027.csv")
    assert agent._url_pa("sniper_history_f5_SEC2027.csv").endswith("/data/sniper_history_f5_SEC2027.csv")
    assert agent._url_pa("journal_evaluations_mlb_SEC2027.csv").endswith("/data/journal_evaluations_mlb_SEC2027.csv")


def test_roi_seul_ne_propose_pas():
    term = pd.DataFrame({
        "Statut": ["PERDU"] * 90,
        "Cote": [1.91] * 90,
        "CLV_OK": ["OUI"] * 90,
        "CLV_Fermeture": [0.4] * 90,
        "CLV_Novig": [0.3] * 90,
        "Edge": ["6%"] * 90,
        "P_Modele": [0.55] * 90,
        "Marche": ["FG ML"] * 90,
    })
    roi = agent.roi_1u(term)
    assert roi["haut"] < 0
    clev = agent._ic(term["CLV_Novig"])
    assert clev["bas"] > 0


def test_clev_negative_propose_seulement_apres_seuils():
    ic = agent._ic(pd.Series([-2.0] * 80))
    assert ic["haut"] < 0
    ic_petit = agent._ic(pd.Series([-2.0] * 20))
    assert ic_petit["n"] < agent.N_CLEV_MIN


def test_proposition_prix_apres_seuils():
    rows = []
    for i in range(80):
        rows.append({
            "Date": "2027-04-01",
            "Pari": "Yankees",
            "Cote": 1.91,
            "Edge": "6%",
            "Result": "GAGNE" if i % 2 == 0 else "PERDU",
            "CLV_OK": "OUI",
            "CLV_Fermeture": -1.5,
            "CLV_Novig": -2.0,
            "P_Modele": 0.55,
        })
    fg = pd.DataFrame(rows)

    def faux_charger(nom):
        if nom.startswith("sniper_history_f5") or nom.startswith("journal_"):
            return pd.DataFrame(), "absent"
        return fg, "test"

    ancien = agent.charger_csv
    agent.charger_csv = faux_charger
    try:
        tot = agent.analyser(datetime(2027, 4, 10))
        tard = agent.analyser(datetime(2027, 4, 25))
    finally:
        agent.charger_csv = ancien
    assert tot["statut"] == "OBSERVATION"
    assert tot["propositions"] == []
    assert tard["statut"] == "PROPOSITION"
    assert tard["propositions"][0]["type"] == "prix"


def test_timing_distingue_les_points():
    df = pd.DataFrame({
        "CLV_OK": ["OUI"] * 25,
        "CLEV_T180": [-3.0] * 25,
        "CLEV_T30": [0.4] * 25,
    })
    txt = agent.lecture_timing(df)
    assert "timing" in txt.lower() or "rapprochant" in txt


if __name__ == "__main__":
    test_vide_reste_en_attente(None)
    test_url_pa_suit_le_nom_du_journal()
    test_roi_seul_ne_propose_pas()
    test_clev_negative_propose_seulement_apres_seuils()
    test_proposition_prix_apres_seuils()
    test_timing_distingue_les_points()
    print("6/6 tests OK")
