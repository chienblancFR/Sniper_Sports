#!/usr/bin/env python3
"""Contrôles de la calibration Platt MLB. Lancer : python test_calib_mlb.py"""
from __future__ import annotations

import pandas as pd

from mlb_calib import appliquer_platt, calibrer_prob, charger_calib, marche_calib
from utils_mlb_dashboard import preparer_calibration_mlb


def test_platt_rapproche_une_proba_trop_haute():
    calib = charger_calib()
    assert "FG_ML" in calib and "F5_OU" in calib
    p_ml = appliquer_platt(0.55, calib["FG_ML"]["a"], calib["FG_ML"]["b"])
    p_f5 = appliquer_platt(0.63, calib["F5_OU"]["a"], calib["F5_OU"]["b"])
    assert p_ml < 0.55
    assert p_f5 < 0.63
    assert 0.40 < p_ml < 0.52
    assert 0.50 < p_f5 < 0.60


def test_marches_et_interrupteur():
    assert marche_calib("", "ML") == "FG_ML"
    assert marche_calib("F5 ", "OVER") == "F5_OU"
    assert marche_calib("F5 ", "ML") is None
    assert marche_calib("", "UNDER") is None
    calib = charger_calib()
    assert calibrer_prob(0.70, "FG_ML", calib, {"FG_ML": False}) == 0.70
    assert calibrer_prob(0.70, None, calib, {"FG_ML": True}) == 0.70
    assert calibrer_prob(0.70, "FG_ML", {}, {"FG_ML": True}) == 0.70


def test_brier_2026_baisse_sur_les_tickets_ayant_servi_au_reglage():
    calib = charger_calib()

    def prep(path):
        df = pd.read_csv(path)
        res = df["Result"].astype(str)
        y = res.str.contains("GAGN", case=False) | res.str.contains("Gagn", case=False)
        # Les CSV de sauvegarde peuvent être en mojibake : garder GAGN / PERDU après réparation simple.
        def issue(val):
            s = str(val)
            try:
                s = s.encode("latin-1").decode("utf-8")
            except Exception:
                pass
            u = s.upper()
            if "GAGN" in u:
                return 1.0
            if "PERDU" in u:
                return 0.0
            return None
        out = df.copy()
        out["y"] = out["Result"].map(issue)
        out["Cote"] = pd.to_numeric(out["Cote"])
        out["edge"] = pd.to_numeric(
            out["Edge"].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
        )
        out["p"] = out["edge"] / 100.0 + 1.0 / out["Cote"]
        return out[out["y"].notna() & out["p"].between(0.05, 0.95)]

    fg = prep("mlb_saison_backups/sniper_history_SEC2026_backup_20260929_1821.csv")
    f5 = prep("mlb_saison_backups/sniper_history_f5_SEC2026_backup_20260929_1821.csv")
    ml = fg[~fg["Pari"].astype(str).str.upper().str.contains("OVER|UNDER")]
    for nom, df, cle in (("ML", ml, "FG_ML"), ("F5", f5, "F5_OU")):
        brut = float(((df["p"] - df["y"]) ** 2).mean())
        cal = df["p"].map(lambda p: appliquer_platt(p, calib[cle]["a"], calib[cle]["b"]))
        apres = float(((cal - df["y"]) ** 2).mean())
        assert apres < brut, (nom, brut, apres)
        assert abs(float(cal.mean()) - float(df["y"].mean())) < 0.01


def test_dashboard_score_la_proba_du_pari_pas_la_renormalisee():
    # Cas 2027 : Edge vient de la proba calibrée 51 %, P_Modele renormalisé vaudrait 61 %.
    df = pd.DataFrame({
        "Cote": [1.80, 2.00],
        "Edge": ["-4.4%", "6.0%"],
        "Result": ["❌ PERDU", "✅ GAGNÉ"],
        "P_Modele": [0.607, 0.560],
        "P_Brute": [0.615, 0.640],
    })
    cal = preparer_calibration_mlb(df)
    assert abs(float(cal.iloc[0]["p_model"]) - (-0.044 + 1 / 1.80)) < 1e-6
    assert abs(float(cal.iloc[1]["p_model"]) - 0.560) < 1e-6


if __name__ == "__main__":
    test_platt_rapproche_une_proba_trop_haute()
    test_marches_et_interrupteur()
    test_brier_2026_baisse_sur_les_tickets_ayant_servi_au_reglage()
    test_dashboard_score_la_proba_du_pari_pas_la_renormalisee()
    print("4/4 tests OK")
