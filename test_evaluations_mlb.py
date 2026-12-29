#!/usr/bin/env python3
"""Journal des lignes MLB évaluées. Lancer : python test_evaluations_mlb.py"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from mlb_evaluations import JournalEvaluations, preparer_calibration_evaluations


def _ko(heures=2):
    return (datetime.now(timezone.utc) + timedelta(hours=heures)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_une_ligne_par_selection_et_edge_negatif():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eval.csv")
        j = JournalEvaluations(path)
        ko = _ko()
        commun = dict(
            game_id=1, kickoff=ko, match="A @ B", exterieur="A", domicile="B",
            marche="FG_ML", pari="B", ligne=None, p_brute=0.42, p_modele=0.40,
        )
        j.enregistrer(**commun, cote=2.40, edge=-0.017)
        commun["p_brute"] = 0.44
        commun["p_modele"] = 0.41
        j.enregistrer(**commun, cote=2.20, edge=0.010)
        j.sauver()
        df = pd.read_csv(path)
        assert len(df) == 1
        assert float(df.loc[0, "Cote_Premiere"]) == 2.40
        assert float(df.loc[0, "Cote_Derniere"]) == 2.20
        assert float(df.loc[0, "Edge_Premier"]) < 0
        assert df.loc[0, "Pris"] == "NON"
        assert df.loc[0, "Resultat"] == "EN_ATTENTE"
        assert str(df.loc[0, "Cote_Fermeture"]).strip() in ("", "nan")
        assert df.loc[0, "CLV_OK"] == "NON"


def test_apres_coup_d_envoi_la_ligne_ne_bouge_plus():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eval.csv")
        j = JournalEvaluations(path)
        passe = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        j.enregistrer(
            game_id=2, kickoff=passe, match="A @ B", exterieur="A", domicile="B",
            marche="FG_ML", pari="A", ligne=None, cote=1.90, p_brute=0.55,
            p_modele=0.52, edge=0.01,
        )
        assert j.rows == []


def test_reglement_et_calibration_hors_push():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eval.csv")
        j = JournalEvaluations(path)
        ko = _ko()
        for i, pari in enumerate(("OVER 8.5", "UNDER 8.5", "OVER 9.0")):
            j.enregistrer(
                game_id=3, kickoff=ko, match="A @ B", exterieur="A", domicile="B",
                marche="FG_OU", pari=pari, ligne=8.5, cote=1.91,
                p_brute=0.60, p_modele=0.52, edge=0.01,
            )
        j.marquer_pris(3, "OVER 8.5")

        def settle(row):
            if row["Pari"] == "OVER 9.0":
                return {"resultat": "PUSH", "score_ext": 4, "score_dom": 5}
            if row["Pari"] == "OVER 8.5":
                return {"resultat": "GAGNE", "score_ext": 5, "score_dom": 4}
            return {"resultat": "PERDU", "score_ext": 5, "score_dom": 4}

        assert j.regler(settle) == 3
        j.sauver()
        df = pd.read_csv(path)
        assert set(df["Resultat"]) == {"GAGNE", "PERDU", "PUSH"}
        assert (df.loc[df["Pari"] == "OVER 8.5", "Pris"] == "OUI").all()
        cal = preparer_calibration_evaluations(df)
        assert len(cal) == 2
        assert set(cal["outcome"]) == {0.0, 1.0}


def test_cloture_ne_remplace_pas_la_derniere_cote_modele():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eval.csv")
        j = JournalEvaluations(path)
        j.enregistrer(
            game_id=4, kickoff=_ko(), match="A @ B", exterieur="A", domicile="B",
            marche="FG_ML", pari="B", ligne=None, cote=2.10, p_brute=0.48,
            p_modele=0.47, edge=-0.01,
        )
        j.actualiser_cloture(4, "B", 1.95, p_close=0.50, minutes_avant=18)
        row = j.rows[0]
        assert float(row["Cote_Derniere"]) == 2.10
        assert float(row["Cote_Fermeture"]) == 1.95
        assert abs(float(row["CLV"]) - ((2.10 / 1.95) - 1.0) * 100) < 0.02
        assert abs(float(row["CLEV"]) - ((2.10 * 0.50) - 1.0) * 100) < 0.02
        assert row["CLV_OK"] == "OUI"


def test_checkpoints_gardent_la_meme_ligne_sans_ecraser():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eval.csv")
        j = JournalEvaluations(path)
        ko = (datetime.now(timezone.utc) + timedelta(minutes=175)).strftime("%Y-%m-%dT%H:%M:%SZ")
        commun = dict(
            game_id=5, kickoff=ko, match="A @ B", exterieur="A", domicile="B",
            marche="FG_ML", pari="B", ligne=None, p_brute=0.48, p_modele=0.47,
        )
        j.enregistrer(**commun, cote=2.20, edge=-0.02)
        assert j.rows[0]["Cote_T180"] == "2.200"
        assert j.rows[0]["Cote_T120"] == ""
        commun["kickoff"] = (datetime.now(timezone.utc) + timedelta(minutes=100)).strftime("%Y-%m-%dT%H:%M:%SZ")
        j.enregistrer(**commun, cote=2.05, edge=0.01)
        assert j.rows[0]["Cote_T180"] == "2.200"
        assert j.rows[0]["Cote_T120"] == "2.050"
        j.actualiser_cloture(5, "B", 1.95, p_close=0.51, minutes_avant=12)
        row = j.rows[0]
        assert abs(float(row["CLEV_T180"]) - ((2.20 * 0.51) - 1.0) * 100) < 0.05
        assert abs(float(row["CLEV_T120"]) - ((2.05 * 0.51) - 1.0) * 100) < 0.05
        assert row["CLEV_T60"] == ""


def test_csv_sans_colonnes_ne_casse_pas_la_calibration():
    df = pd.DataFrame({"Match": ["A @ B"], "Cote": [1.9]})
    cal = preparer_calibration_evaluations(df)
    assert cal.empty


if __name__ == "__main__":
    test_une_ligne_par_selection_et_edge_negatif()
    test_apres_coup_d_envoi_la_ligne_ne_bouge_plus()
    test_reglement_et_calibration_hors_push()
    test_cloture_ne_remplace_pas_la_derniere_cote_modele()
    test_checkpoints_gardent_la_meme_ligne_sans_ecraser()
    test_csv_sans_colonnes_ne_casse_pas_la_calibration()
    print("6/6 tests OK")
