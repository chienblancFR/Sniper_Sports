"""Fiche projection NBA : score, écart, total et distributions.

Si le sniper a joint une simulation, la fiche lit ces tirages. Sinon elle
retombe sur la normale. Le moneyline n'est qu'une lecture de l'écart.
"""
from __future__ import annotations

import math
from typing import Any


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sigma_marge(sigma_home: float, sigma_away: float, rho: float) -> float:
    var = sigma_home ** 2 + sigma_away ** 2 - 2.0 * rho * sigma_home * sigma_away
    return math.sqrt(max(var, 1e-6))


def sigma_total(sigma_home: float, sigma_away: float, rho: float) -> float:
    var = sigma_home ** 2 + sigma_away ** 2 + 2.0 * rho * sigma_home * sigma_away
    return math.sqrt(max(var, 1e-6))


def _masse_normale(mu: float, sd: float, lo: float, hi: float) -> float:
    if sd <= 0:
        return 1.0 if lo <= mu <= hi else 0.0
    return max(0.0, _phi((hi - mu) / sd) - _phi((lo - mu) / sd))


def _zone_centrale(mu: float, sd: float, couverture: float = 0.80) -> tuple[float, float, float]:
    """Intervalle centré qui couvre ``couverture`` (défaut 80 %, z ≈ 1.2816)."""
    # Approximation rationnelle suffisante pour l'affichage.
    z = 1.2815515655446004 if abs(couverture - 0.80) < 1e-9 else 1.2815515655446004
    lo = mu - z * sd
    hi = mu + z * sd
    masse = _masse_normale(mu, sd, lo, hi)
    return lo, hi, masse


def _plage_plus_frequente(mu: float, sd: float, largeur: float = 8.0) -> tuple[float, float, float]:
    """Fenêtre glissante de ``largeur`` points, calée sur des bornes entières."""
    best = (mu - largeur / 2.0, mu + largeur / 2.0, 0.0)
    start = math.floor(mu - 3.5 * sd)
    end = math.ceil(mu + 3.5 * sd)
    x = float(start)
    while x <= end:
        masse = _masse_normale(mu, sd, x, x + largeur)
        if masse > best[2]:
            best = (x, x + largeur, masse)
        x += 1.0
    return best


def histogramme_normal(mu: float, sd: float, pas: float = 2.0, n_sd: float = 3.2) -> list[dict[str, float]]:
    lo = math.floor((mu - n_sd * sd) / pas) * pas
    hi = math.ceil((mu + n_sd * sd) / pas) * pas
    bins = []
    x = lo
    while x < hi - 1e-9:
        bins.append({
            "lo": x,
            "hi": x + pas,
            "mid": x + pas / 2.0,
            "pct": 100.0 * _masse_normale(mu, sd, x, x + pas),
        })
        x += pas
    return bins


def _cote_juste(p: float) -> float | None:
    if p is None or p <= 0.01 or p >= 0.99:
        return None
    return round(1.0 / p, 2)


def construire_fiche_nba(
    *,
    home: str,
    away: str,
    probas: dict[str, Any],
    ligne_spread: float | None = None,
    ligne_total: float | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construit la fiche à partir des probas modèle (après absences)."""
    mu_h = float(probas["mu_home"])
    mu_a = float(probas["mu_away"])
    sig_h = float(probas.get("sigma_home") or 12.0)
    sig_a = float(probas.get("sigma_away") or 12.0)
    rho = float(probas.get("rho") or 0.0)
    sd_m = sigma_marge(sig_h, sig_a, rho)
    sd_t = sigma_total(sig_h, sig_a, rho)
    mu_marge = mu_a - mu_h  # extérieur − domicile, lecture carte
    mu_tot = mu_h + mu_a
    p_home = _phi((mu_h - mu_a) / sd_m)
    p_away = 1.0 - p_home
    p_serre = _masse_normale(mu_h - mu_a, sd_m, -5.0, 5.0)
    z_m = _zone_centrale(mu_marge, sd_m)
    z_t = _zone_centrale(mu_tot, sd_t)
    mode_m = _plage_plus_frequente(mu_marge, sd_m)
    mode_t = _plage_plus_frequente(mu_tot, sd_t)

    cover_home = cover_away = None
    if ligne_spread is not None:
        # ligne domicile : P(marge domicile + ligne > 0)
        p_cov, _, p_opp = _prob_ligne(mu_h - mu_a, sd_m, -float(ligne_spread))
        cover_home, cover_away = p_cov, p_opp
    p_over = p_under = None
    if ligne_total is not None:
        p_over, _, p_under = _prob_ligne(mu_tot, sd_t, float(ligne_total))

    fiche = {
        "home": home,
        "away": away,
        "mu_home": round(mu_h, 2),
        "mu_away": round(mu_a, 2),
        "score_home": int(round(mu_h)),
        "score_away": int(round(mu_a)),
        "p_home": round(p_home, 4),
        "p_away": round(p_away, 4),
        "cote_home": _cote_juste(p_home),
        "cote_away": _cote_juste(p_away),
        "p_ecart_5": round(p_serre, 4),
        "marge_ext": round(mu_marge, 2),
        "total": round(mu_tot, 2),
        "sd_marge": round(sd_m, 2),
        "sd_total": round(sd_t, 2),
        "zone_marge": [round(z_m[0], 1), round(z_m[1], 1), round(z_m[2], 4)],
        "zone_total": [round(z_t[0], 1), round(z_t[1], 1), round(z_t[2], 4)],
        "mode_marge": [round(mode_m[0], 1), round(mode_m[1], 1), round(mode_m[2], 4)],
        "mode_total": [round(mode_t[0], 1), round(mode_t[1], 1), round(mode_t[2], 4)],
        "hist_marge": histogramme_normal(mu_marge, sd_m),
        "hist_total": histogramme_normal(mu_tot, sd_t, pas=4.0),
        "ligne_spread": ligne_spread,
        "ligne_total": ligne_total,
        "p_cover_home": None if cover_home is None else round(cover_home, 4),
        "p_cover_away": None if cover_away is None else round(cover_away, 4),
        "p_over": None if p_over is None else round(p_over, 4),
        "p_under": None if p_under is None else round(p_under, 4),
        "sigma_home": round(sig_h, 3),
        "sigma_away": round(sig_a, 3),
        "rho": round(rho, 4),
    }
    sim = probas.get("simulation") or {}
    if sim.get("n"):
        fiche.update(_fiche_depuis_simulation(fiche, sim, ligne_spread, ligne_total))
    if meta:
        fiche.update(meta)
    return fiche


def _fiche_depuis_simulation(fiche, sim, ligne_spread, ligne_total) -> dict:
    from nba_sim import plage_plus_frequente

    p_home = float(sim["p_home"])
    p_away = float(sim["p_away"])
    out = {
        "score_home": int(round(float(sim["score_home_moy"]))),
        "score_away": int(round(float(sim["score_away_moy"]))),
        "mu_home": float(sim["score_home_moy"]),
        "mu_away": float(sim["score_away_moy"]),
        "p_home": round(p_home, 4),
        "p_away": round(p_away, 4),
        "cote_home": _cote_juste(p_home),
        "cote_away": _cote_juste(p_away),
        "p_ecart_5": round(float(sim["p_ecart_5"]), 4),
        "marge_ext": round(float(sim["marge_ext_moy"]), 2),
        "total": round(float(sim["total_moy"]), 2),
        "sd_marge": round(float(sim["sd_marge"]), 2),
        "sd_total": round(float(sim["sd_total"]), 2),
        "zone_marge": sim.get("zone_marge") or fiche["zone_marge"],
        "zone_total": sim.get("zone_total") or fiche["zone_total"],
        "hist_marge": sim.get("hist_marge") or fiche["hist_marge"],
        "hist_total": sim.get("hist_total") or fiche["hist_total"],
        "sim_n": int(sim["n"]),
        "sim_se": sim.get("se_home"),
        "p_prolongation": sim.get("p_prolongation"),
    }
    hm = sim.get("hist_marge") or []
    ht = sim.get("hist_total") or []
    if hm:
        mode = plage_plus_frequente(hm, largeur_bins=4)
        out["mode_marge"] = [round(mode[0], 1), round(mode[1], 1), round(mode[2], 4)]
    if ht:
        mode = plage_plus_frequente(ht, largeur_bins=2)
        out["mode_total"] = [round(mode[0], 1), round(mode[1], 1), round(mode[2], 4)]
    if ligne_spread is not None and sim.get("spread"):
        ligne = ligne_spread if ligne_spread in sim["spread"] else None
        if ligne is None:
            for k in sim["spread"]:
                try:
                    if abs(float(k) - float(ligne_spread)) < 0.05:
                        ligne = k
                        break
                except (TypeError, ValueError):
                    continue
        if ligne is not None:
            pr = sim["spread"][ligne]
            out["p_cover_home"] = pr.get("domicile")
            out["p_cover_away"] = pr.get("exterieur")
    if ligne_total is not None and sim.get("total"):
        ligne = ligne_total if ligne_total in sim["total"] else None
        if ligne is None:
            for k in sim["total"]:
                try:
                    if abs(float(k) - float(ligne_total)) < 0.05:
                        ligne = k
                        break
                except (TypeError, ValueError):
                    continue
        if ligne is not None:
            pr = sim["total"][ligne]
            out["p_over"] = pr.get("over")
            out["p_under"] = pr.get("under")
    return out


def _prob_ligne(mu: float, sd: float, ligne: float) -> tuple[float, float, float]:
    """P(X > ligne), push, P(X < ligne) avec correction de continuité si ligne entière."""
    if sd <= 0:
        if mu > ligne:
            return 1.0, 0.0, 0.0
        if mu < ligne:
            return 0.0, 0.0, 1.0
        return 0.0, 1.0, 0.0
    if float(ligne).is_integer():
        p_under = _phi((ligne - 0.5 - mu) / sd)
        p_over = 1.0 - _phi((ligne + 0.5 - mu) / sd)
        p_push = max(0.0, 1.0 - p_over - p_under)
        return p_over, p_push, p_under
    p_over = 1.0 - _phi((ligne - mu) / sd)
    return p_over, 0.0, 1.0 - p_over
