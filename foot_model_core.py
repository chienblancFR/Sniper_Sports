"""
Briques mathématiques partagées sniper_bot_foot.py ↔ backtest_football.py.

Une seule implémentation par formule pour garantir la parité live / backtest :
normalisation Dixon-Coles, mélange venue/global, shrink vers le no-vig,
Kelly sur la probabilité finale, choix de ρ, plafond des malus λ.
"""
from __future__ import annotations

import os

import numpy as np


def _env_float(key: str, default: str) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Totaux : shrink modèle ↔ no-vig Pinnacle (remplace le blend EV poids_dyn)
FOOT_TOTALS_SHRINK_ACTIF = _env_bool("FOOT_TOTALS_SHRINK_ACTIF", True)
FOOT_TOTALS_SHRINK_W = _env_float("FOOT_TOTALS_SHRINK_W", "0.70")
FOOT_TOTALS_MAX_DESACCORD = _env_float("FOOT_TOTALS_MAX_DESACCORD", "0.08")
# Marge 2-way supposée quand la cote partenaire manque (no-vig ≈ cote × (1 + marge))
FOOT_MARGE_DEFAUT = _env_float("FOOT_MARGE_DEFAUT", "0.03")
# Plancher du multiplicateur λ cumulé (blessures × rotation × compo) : 0.80 = −20 % max
FOOT_MALUS_PLANCHER = _env_float("FOOT_MALUS_PLANCHER", "0.80")
# Luck/PDO standings : off = neutre (le xG exclut déjà la finition) ; legacy = ancienne formule
FOOT_LUCK_MODE = os.environ.get("FOOT_LUCK_MODE", "off").strip().lower()
# Prior N-1 sur les moyennes de buts ligue (en matchs équivalents ; 0 = off)
FOOT_LIGUE_AVG_PRIOR_N = _env_float("FOOT_LIGUE_AVG_PRIOR_N", "60")
# ρ DC aux bornes = non identifié → repli sur ρ statique
RHO_BORNE_HAUTE = -0.002
RHO_BORNE_BASSE = -0.395


def normaliser_dc(log_a: np.ndarray, log_d: np.ndarray, log_g: float) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Reparamétrisation sans effet sur la vraisemblance :
    λ_home = exp(a_h + d_a + g), λ_away = exp(a_a + d_h).
    Centrer log_d (moyenne défense = 1) se compense sur log_a, pas sur γ,
    sinon λ_away est faussé. Aucun recalage sur μ externe.
    """
    log_a = np.asarray(log_a, dtype=float).copy()
    log_d = np.asarray(log_d, dtype=float).copy()
    m = float(np.mean(log_d))
    log_d -= m
    log_a += m
    return log_a, log_d, float(np.exp(log_g))


def lambdas_moyens_dc(params: dict, matches: list[tuple[int, int]]) -> tuple[float, float]:
    """λ moyens prédits par DC sur une liste (home_id, away_id) — test de normalisation."""
    teams = params.get("teams") or {}
    lh, la = [], []
    for h, a in matches:
        if h in teams and a in teams:
            lh.append(teams[h]["attack"] * teams[a]["defense"] * params["gamma"])
            la.append(teams[a]["attack"] * teams[h]["defense"])
    if not lh:
        return float("nan"), float("nan")
    return float(np.mean(lh)), float(np.mean(la))


def choisir_rho(rho_dc: float | None, rho_fallback: float) -> float:
    if rho_dc is None:
        return rho_fallback
    r = float(rho_dc)
    if r >= RHO_BORNE_HAUTE or r <= RHO_BORNE_BASSE:
        return rho_fallback
    return r


def melanger_venue(
    spec_off: float, spec_def: float, glob_off: float, glob_def: float, n_spec: int,
    avg_off_venue: float, avg_def_venue: float, avg_all: float, max_spec: float = 0.80,
) -> tuple[float, float]:
    """
    Blend stats venue-spécifiques et globales. Le global (échelle moyenne toutes venues)
    est remis à l'échelle de la venue avant mélange pour ne pas écraser l'avantage domicile.
    """
    w = min(max_spec, (n_spec / 10.0) * max_spec)
    base = avg_all or 1.0
    g_off = glob_off * (avg_off_venue / base) if avg_off_venue else glob_off
    g_def = glob_def * (avg_def_venue / base) if avg_def_venue else glob_def
    return spec_off * w + g_off * (1.0 - w), spec_def * w + g_def * (1.0 - w)


def luck_legacy(gf_pg: float, ga_pg: float, league_gf: float, league_ga: float) -> float:
    gf_ratio = gf_pg / (league_gf or 1)
    ga_ratio = ga_pg / (league_ga or 1)
    pdo = (gf_ratio + (2.0 - ga_ratio)) / 2.0
    return 1.0 - (pdo - 1.0) * 0.30


def facteur_luck(gf_pg: float, ga_pg: float, league_gf: float, league_ga: float) -> float:
    if FOOT_LUCK_MODE == "legacy":
        return luck_legacy(gf_pg, ga_pg, league_gf, league_ga)
    return 1.0


def moyenne_avec_prior(m_courant: float | None, n_courant: float, m_prior: float | None) -> float | None:
    """Moyenne de buts ligue régressée vers N-1 tant que l'échantillon est petit."""
    if m_prior is None or FOOT_LIGUE_AVG_PRIOR_N <= 0:
        return m_courant
    if not m_courant or n_courant <= 0:
        return m_prior
    w = n_courant / (n_courant + FOOT_LIGUE_AVG_PRIOR_N)
    return w * m_courant + (1.0 - w) * m_prior


def cote_novig(cote: float, cote_partenaire: float | None, fair_2way) -> tuple[float, bool]:
    """(cote no-vig, partenaire_trouvé). Sans partenaire : marge par défaut, jamais la cote brute."""
    if cote_partenaire and cote_partenaire > 1.0:
        c = fair_2way(cote, cote_partenaire)
        if c and c > 1.0:
            return float(c), True
    return float(cote) * (1.0 + FOOT_MARGE_DEFAUT), False


def ajuster_ev(ev_raw: float, p_raw: float | None, p_new: float | None) -> float:
    if p_raw is None or p_new is None or p_raw <= 1e-6:
        return ev_raw
    ratio = float(np.clip(p_new / p_raw, 0.05, 3.0))
    return (1.0 + ev_raw) * ratio - 1.0


def shrink_p(p_modele: float, cote_nv: float, w_modele: float) -> float:
    p = float(np.clip(p_modele, 0.001, 0.999))
    w = float(np.clip(w_modele, 0.0, 1.0))
    p_mkt = float(np.clip(1.0 / float(cote_nv), 0.001, 0.999))
    return float(np.clip(w * p + (1.0 - w) * p_mkt, 0.001, 0.999))


def desaccord(p_modele: float, cote_nv: float) -> float:
    return abs(float(p_modele) - float(np.clip(1.0 / float(cote_nv), 0.001, 0.999)))


def kelly_final(ev_final: float, cote: float) -> float:
    """Kelly binaire sur l'EV final (après calibration + shrink) : f = EV / (cote − 1)."""
    if cote <= 1.0 or ev_final <= 0:
        return 0.0
    return float(ev_final) / (float(cote) - 1.0)


def plafonner_mult(mult: float) -> float:
    return max(FOOT_MALUS_PLANCHER, min(1.0, float(mult)))


def evaluer_candidat_totals(
    ev_modele: float, p_modele: float, cote: float, cote_nv: float,
) -> tuple[float | None, float, str]:
    """
    Totaux : (ev_final | None si désaccord, p_finale, raison).
    Même logique que l'AH : filtre désaccord puis shrink vers le no-vig, EV à la cote prise.
    """
    if FOOT_TOTALS_MAX_DESACCORD > 0 and desaccord(p_modele, cote_nv) > FOOT_TOTALS_MAX_DESACCORD:
        return None, p_modele, "DESACCORD"
    if not FOOT_TOTALS_SHRINK_ACTIF:
        return ev_modele, p_modele, ""
    p_s = shrink_p(p_modele, cote_nv, FOOT_TOTALS_SHRINK_W)
    return ajuster_ev(ev_modele, p_modele, p_s), p_s, ""
