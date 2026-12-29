"""
Calibration MLB préparée sur les tickets 2026.

Platt : p' = sigmoid(a + b * logit(p)).
Marchés : Full Game Moneyline et F5 Over/Under.
Le Full Game Over/Under garde le recalage E2 déjà en place.
Ajusté sur les tickets déjà sélectionnés en 2026 : le vrai test est 2027.
"""
from __future__ import annotations

import json
import math
import os

FICHIER_DEFAUT = "mlb_calib_platt.json"


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def appliquer_platt(p: float, a: float, b: float) -> float:
    z = float(a) + float(b) * _logit(p)
    if z >= 0:
        q = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        q = ez / (1.0 + ez)
    return min(max(q, 1e-6), 1.0 - 1e-6)


def charger_calib(path: str | None = None) -> dict:
    chemin = path or os.environ.get("MLB_CALIB_FICHIER", FICHIER_DEFAUT)
    if not os.path.isabs(chemin):
        chemin = os.path.join(os.path.dirname(os.path.abspath(__file__)), chemin)
    if not os.path.isfile(chemin):
        return {}
    with open(chemin, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def marche_calib(prefixe: str, type_pari: str) -> str | None:
    f5 = "F5" in str(prefixe).upper()
    ou = str(type_pari).upper() in ("OVER", "UNDER")
    if not f5 and not ou:
        return "FG_ML"
    if f5 and ou:
        return "F5_OU"
    return None


def calibrer_prob(p: float, marche: str | None, calib: dict, actifs: dict) -> float:
    if not marche or not actifs.get(marche):
        return float(p)
    bloc = calib.get(marche) or {}
    if "a" not in bloc or "b" not in bloc:
        return float(p)
    return appliquer_platt(p, float(bloc["a"]), float(bloc["b"]))
