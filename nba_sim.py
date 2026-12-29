"""Monte Carlo NBA : scores entiers + prolongation.

La normale continue sert de générateur. Les simulations ajoutent ce que la
formule ne fait pas bien : scores discrets, push exacts, match nul puis
prolongation. À N élevé, une proba Monte Carlo converge ; l'erreur type
d'une proba p vaut sqrt(p*(1-p)/N).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def numpy_disponible() -> bool:
    return np is not None


def erreur_type(p: float, n: int) -> float:
    p = min(max(float(p), 0.0), 1.0)
    if n <= 0:
        return 1.0
    return math.sqrt(p * (1.0 - p) / n)


def _seed(texte: str) -> int:
    digest = hashlib.sha256(texte.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def simuler_match_nba(
    mu_home: float,
    mu_away: float,
    sigma_home: float,
    sigma_away: float,
    rho: float,
    n: int = 100_000,
    seed_key: str = "",
    lignes_spread: list | None = None,
    lignes_total: list | None = None,
) -> dict[str, Any]:
    """Simule ``n`` matchs. Scores réglementaires arrondis, nul puis prolongation."""
    if np is None:
        raise RuntimeError("numpy requis pour les simulations NBA")
    n = int(max(1_000, min(int(n), 500_000)))
    rng = np.random.default_rng(_seed(seed_key or f"{mu_home:.2f}|{mu_away:.2f}|{n}"))
    rho = float(max(-0.95, min(0.95, rho)))
    z_h = rng.standard_normal(n)
    z_a = rho * z_h + math.sqrt(max(1.0 - rho * rho, 1e-9)) * rng.standard_normal(n)
    home = np.rint(mu_home + sigma_home * z_h).astype(np.int32)
    away = np.rint(mu_away + sigma_away * z_a).astype(np.int32)
    np.maximum(home, 40, out=home)
    np.maximum(away, 40, out=away)

    # Prolongation : ~5 minutes, même rythme, jusqu'à 4 prolongations.
    ot_sd_h = max(float(sigma_home) * math.sqrt(5.0 / 48.0), 1.5)
    ot_sd_a = max(float(sigma_away) * math.sqrt(5.0 / 48.0), 1.5)
    ot_mu_h = float(mu_home) * 5.0 / 48.0
    ot_mu_a = float(mu_away) * 5.0 / 48.0
    n_ot = np.zeros(n, dtype=np.int16)
    for _ in range(4):
        tied = home == away
        if not np.any(tied):
            break
        k = int(tied.sum())
        home[tied] += np.maximum(np.rint(ot_mu_h + ot_sd_h * rng.standard_normal(k)).astype(np.int32), 0)
        away[tied] += np.maximum(np.rint(ot_mu_a + ot_sd_a * rng.standard_normal(k)).astype(np.int32), 0)
        n_ot[tied] += 1
    still = home == away
    if np.any(still):
        # Dernier recours : un panier au côté dont le mu est le plus haut.
        if mu_home >= mu_away:
            home[still] += 1
        else:
            away[still] += 1

    marge_home = home.astype(np.int32) - away.astype(np.int32)
    total = home.astype(np.int32) + away.astype(np.int32)
    p_home = float(np.mean(home > away))
    p_away = 1.0 - p_home

    spreads = {}
    for ligne in lignes_spread or []:
        # Domicile couvre si marge domicile + ligne > 0.
        adj = marge_home.astype(np.float64) + float(ligne)
        spreads[ligne] = {
            "domicile": round(float(np.mean(adj > 0)), 4),
            "push": round(float(np.mean(adj == 0)), 4),
            "exterieur": round(float(np.mean(adj < 0)), 4),
        }
    totals = {}
    for ligne in lignes_total or []:
        diff = total.astype(np.float64) - float(ligne)
        totals[ligne] = {
            "over": round(float(np.mean(diff > 0)), 4),
            "push": round(float(np.mean(diff == 0)), 4),
            "under": round(float(np.mean(diff < 0)), 4),
        }

    marge_ext = away.astype(np.int32) - home.astype(np.int32)
    return {
        "n": n,
        "p_home": round(p_home, 4),
        "p_away": round(p_away, 4),
        "se_home": round(erreur_type(p_home, n), 4),
        "score_home_moy": round(float(np.mean(home)), 2),
        "score_away_moy": round(float(np.mean(away)), 2),
        "marge_ext_moy": round(float(np.mean(marge_ext)), 2),
        "total_moy": round(float(np.mean(total)), 2),
        "sd_marge": round(float(np.std(marge_ext, ddof=1)), 2),
        "sd_total": round(float(np.std(total, ddof=1)), 2),
        "p_ecart_5": round(float(np.mean(np.abs(marge_home) <= 5)), 4),
        "p_prolongation": round(float(np.mean(n_ot > 0)), 4),
        "spread": spreads,
        "total": totals,
        "hist_marge": _hist_entiers(marge_ext, pas=2),
        "hist_total": _hist_entiers(total, pas=4),
        "zone_marge": [round(x, 2) for x in zone_empirique(marge_ext)],
        "zone_total": [round(x, 2) for x in zone_empirique(total)],
    }


def _hist_entiers(valeurs, pas: int) -> list[dict[str, float]]:
    if np is None or len(valeurs) == 0:
        return []
    lo = int(np.min(valeurs))
    hi = int(np.max(valeurs))
    lo = (lo // pas) * pas
    bins = []
    n = len(valeurs)
    x = lo
    while x <= hi:
        mask = (valeurs >= x) & (valeurs < x + pas)
        bins.append({
            "lo": float(x),
            "hi": float(x + pas),
            "mid": float(x) + pas / 2.0,
            "pct": 100.0 * float(np.mean(mask)),
        })
        x += pas
    # garde seulement les bins non vides aux extrémités déjà bornés par min/max
    return [b for b in bins if b["pct"] > 0 or True]


def zone_empirique(valeurs, couverture: float = 0.80) -> tuple[float, float, float]:
    if np is None or len(valeurs) == 0:
        return 0.0, 0.0, 0.0
    alpha = (1.0 - couverture) / 2.0
    lo = float(np.quantile(valeurs, alpha))
    hi = float(np.quantile(valeurs, 1.0 - alpha))
    masse = float(np.mean((valeurs >= lo) & (valeurs <= hi)))
    return lo, hi, masse


def plage_plus_frequente(hist: list[dict[str, float]], largeur_bins: int = 4) -> tuple[float, float, float]:
    if not hist:
        return 0.0, 0.0, 0.0
    best = (hist[0]["lo"], hist[0]["hi"], hist[0]["pct"] / 100.0)
    for i in range(len(hist)):
        chunk = hist[i:i + largeur_bins]
        if not chunk:
            continue
        masse = sum(b["pct"] for b in chunk) / 100.0
        if masse > best[2]:
            best = (chunk[0]["lo"], chunk[-1]["hi"], masse)
    return best
