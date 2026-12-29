"""Sniper NBA — bot value bets handicap asiatique / total (paper trading).

Le moneyline est abandonné : redondant avec l'handicap asiatique. La proba
de victoire reste calculée en interne (loi de marge), sans devenir un pari.

Ce module contient :

- La **couche de collecte + cache PIT** (point-in-time, sans look-ahead) :
  récupération bulk (1 appel/saison/measure_type) des box scores et stats
  avancées par match via `nba_api` (stats.nba.com) : ``Base`` (score, W/L),
  ``Advanced`` (OFF_RATING/DEF_RATING/PACE/POSS) et ``Four Factors``
  (EFG%/FTA_RATE/TOV%/OREB% + équivalents adverses) ; fusion en un
  enregistrement par (match, équipe) et index PIT walk-forward (cumul
  pondéré possessions, strictement avant chaque match, pattern identique au
  PIT MoneyPuck de `nhl_sniper_omega.py`) ; calendrier saison
  (``ScheduleLeagueV2``) et scoreboard du jour (module live cdn.nba.com) ;
  cache disque JSON (``data/nba/``), permanent (saisons terminées) ou TTL
  (``NBA_PIT_CACHE_JOURS``, saison en cours).
- Le **moteur mathématique** (ratings Off/Def + Pace avec décroissance
  temporelle, **ajustement adversaire itératif AdjORtg/AdjDRtg** (SoS /
  KenPom additif), **Four Factors** (matchup Off×Def adversaire → ORtg via
  OLS, blend avec le chemin Adj), shrinkage bayésien + blend saison N/N-1,
  ajustements home court/repos/B2B/altitude, distribution bivariée Normale
  sur la marge et le total, probabilités moneyline/spread/total) — voir
  `calculer_probabilites_match_nba()`. Paramètres calibrables dans
  `nba_params.py`.

Intégration Odds API (basketball_nba, Pinnacle) + dévigorage Shin 2-way
(`odds_devig.py`) + shrink modèle↔marché, edge/Kelly fractionnel + cap %
bankroll, line-movement/steam Pinnacle, Kalshi en lecture seule, journal CSV
+ alertes Telegram (paper trading `NBA_DRY_RUN`), et boucle live
`run_sniper_nba()`. Gate lineups live only. Proxy absences v2 live only
(pas d'archives PIT injuries) — scoring/pace, sigma, Platt et edge no-vig
sont partagés avec `backtest_nba.py`.
"""
import copy
import csv
import json
import logging
import math
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path


def _injecter_site_packages_venv_nba():
    """PythonAnywhere « Run » utilise le Python système (sans nba_api).

    Injecte le ``site-packages`` de ``~/venv-nba`` dans ``sys.path``.
    Cherche toutes les versions ``lib/python*/site-packages`` (le Run PA
    n'est pas toujours la même mineure que le venv).
    """
    try:
        import nba_api  # noqa: F401
        return True
    except ImportError:
        pass

    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    racines = []
    env_root = os.environ.get("NBA_VENV_ROOT", "").strip()
    if env_root:
        racines.append(Path(env_root))
    racines.extend([
        Path.home() / "venv-nba",
        Path("/home/chienblanc/venv-nba"),
    ])
    sites = []
    for root in racines:
        lib = root / "lib"
        try:
            if not lib.is_dir():
                continue
        except OSError:
            continue
        pref = lib / py_tag / "site-packages"
        if pref.is_dir():
            sites.append(pref)
        try:
            for site in sorted(lib.glob("python*/site-packages")):
                if site not in sites:
                    sites.append(site)
        except OSError:
            continue

    for site in sites:
        nba_dir = site / "nba_api"
        if not nba_dir.is_dir():
            continue
        path_s = str(site)
        if path_s not in sys.path:
            sys.path.insert(0, path_s)
        try:
            import nba_api  # noqa: F401
            print(f"ℹ️ nba_api via venv site-packages : {site}", flush=True)
            return True
        except ImportError:
            try:
                sys.path.remove(path_s)
            except ValueError:
                pass
    return False


_NBA_API_VIA_VENV = _injecter_site_packages_venv_nba()

try:
    import requests
    from nba_api.stats.endpoints import leaguedashplayerstats, scheduleleaguev2, teamgamelogs
    from nba_api.live.nba.endpoints import scoreboard as live_scoreboard
except ImportError as _nba_imp_err:
    print(
        "❌ nba_api introuvable pour ce Python.\n"
        f"   executable = {sys.executable}\n"
        f"   version    = {sys.version.split()[0]}\n"
        "   → Sur PA, clique Run sur **run_nba_sniper.py** (lance le venv),\n"
        "     ou en Bash :\n"
        "     /home/chienblanc/venv-nba/bin/python /home/chienblanc/nba_sniper.py",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1) from _nba_imp_err

import nba_params
from config_env import load_project_env
from nba_fiche import construire_fiche_nba
from nba_sim import numpy_disponible, simuler_match_nba
from odds_devig import proba_no_vig_shin_2way
from skips_journal import (
    actualiser_clv as skips_actualiser_clv,
    chemin_skips,
    enregistrer_skip,
    marquer_pris as skips_marquer_pris,
    publier_skips,
    regler_skips,
    skips_actif,
    skips_edge_min_pct,
)

load_project_env("nba")

# ==========================================
# ⚙️ CONFIGURATION GLOBALE
# ==========================================
logging.basicConfig(
    filename="nba_sniper.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%d/%m/%Y %H:%M:%S",
)


def _env_bool(key, default=False):
    return os.environ.get(key, str(default)).lower() in ("1", "true", "yes", "on")


def log_nba(msg, level="info"):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"))
    getattr(logging, level, logging.info)(msg)


# Saison en cours, convention "année de fin" (ex. 2027 = saison 2026-27),
# identique à NHL_SEASON pour rester cohérent entre bots du repo.
NBA_SEASON = int(os.environ.get("NBA_SEASON", "2027"))
# TTL cache disque pour la saison en cours (saisons terminées = cache permanent)
NBA_PIT_CACHE_JOURS = int(os.environ.get("NBA_PIT_CACHE_JOURS", "1"))
# Retry/backoff stats.nba.com : timeouts transitoires observés sur
# ScoreboardV3/ScheduleLeagueV2 en exploration (jamais de rate-limit dur sur
# les appels bulk teamgamelogs/leaguegamefinder, 1 appel/saison).
NBA_API_MAX_RETRIES = int(os.environ.get("NBA_API_MAX_RETRIES", "3"))
NBA_API_TIMEOUT = int(os.environ.get("NBA_API_TIMEOUT", "30"))
NBA_API_RETRY_BACKOFF = float(os.environ.get("NBA_API_RETRY_BACKOFF", "2.0"))

# Odds API (secret partagé common.env) + canal Telegram dédié optionnel
# (pattern MLB_TELEGRAM_* — vide = repli sur le canal commun TELEGRAM_*).
ODDS_API_KEY = os.environ.get("API_ODDS_KEY", "")
NBA_TELEGRAM_TOKEN = os.environ.get("NBA_TELEGRAM_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
NBA_TELEGRAM_CHAT_ID = os.environ.get("NBA_TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID", "")

# Fenêtre de scan live (heures avant tip-off) — matchs du programme du jour.
NBA_SCAN_HEURES_AVANCE = float(os.environ.get("NBA_SCAN_HEURES_AVANCE", "12"))

# Gate lineups / absences (pattern NHL_ATTENDRE_GARDIENS_CONFIRMES) — live only.
# true = aucun pari tant que lineups pas « prêts » (voir `lineups_sont_confirmes_nba`).
NBA_ATTENDRE_LINEUPS_CONFIRMES = _env_bool("NBA_ATTENDRE_LINEUPS_CONFIRMES", True)
# Minutes avant tip : used seulement si ``NBA_LINEUP_REQUIRE_STARTERS=false``
# (repli « injuries OK dans la fenêtre »). Défaut 240 = 4 h.
NBA_LINEUP_CONFIRM_MINUTES = float(os.environ.get("NBA_LINEUP_CONFIRM_MINUTES", "240"))
# true = exiger starters confirmés (Rotowire confirmed / ESPN 5+5) sauf si EXPECTED OK.
NBA_LINEUP_REQUIRE_STARTERS = _env_bool("NBA_LINEUP_REQUIRE_STARTERS", True)
# Rotowire public (expected tôt dans la journée, confirmed ~60–90 min avant tip).
NBA_LINEUP_ROTOWIRE_ACTIF = _env_bool("NBA_LINEUP_ROTOWIRE_ACTIF", True)
NBA_LINEUP_ROTOWIRE_TTL_S = float(os.environ.get("NBA_LINEUP_ROTOWIRE_TTL_S", "90"))
# false (défaut) = uniquement lineups **confirmées** (Rotowire confirmed / ESPN 5+5).
# true = assouplir : Expected Rotowire OK dans NBA_LINEUP_EXPECTED_MINUTES (paper soft).
NBA_LINEUP_ACCEPT_EXPECTED = _env_bool("NBA_LINEUP_ACCEPT_EXPECTED", False)
NBA_LINEUP_EXPECTED_MINUTES = float(os.environ.get("NBA_LINEUP_EXPECTED_MINUTES", "720"))
# Poll plus fréquent (s) quand tip dans ≤ H h et lineups pas encore prêts.
NBA_LINEUP_POLL_PROCHE_TIP_H = float(os.environ.get("NBA_LINEUP_POLL_PROCHE_TIP_H", "3"))
NBA_LINEUP_POLL_PROCHE_TIP_S = float(os.environ.get("NBA_LINEUP_POLL_PROCHE_TIP_S", "90"))
# Ajuster mu pour joueurs Out/Doubtful (proxy minutes×surplus pts).
NBA_ABSENCES_ACTIF = _env_bool("NBA_ABSENCES_ACTIF", True)
NBA_STAR_MIN_MPG = float(os.environ.get("NBA_STAR_MIN_MPG", "20"))
# Niveau « remplaçant » PPG : surplus = max(0, PPG − replacement).
NBA_STAR_REPLACEMENT_PPG = float(os.environ.get("NBA_STAR_REPLACEMENT_PPG", "8.0"))
# Multiplicateur global du proxy v2 (0.35 ≈ 1/3 de l'ancien impact brut).
NBA_STAR_IMPACT_SCALE = float(os.environ.get("NBA_STAR_IMPACT_SCALE", "0.35"))
# Part de l'impact reportée sur l'adversaire (0.70 → le total ne baisse que de 0.30×impact).
NBA_ABSENCE_OPP_SHARE = float(os.environ.get("NBA_ABSENCE_OPP_SHARE", "0.70"))
# Si |Δ total| dû aux absences dépasse ce seuil (pts), on ne trade pas TOTAL.
NBA_TOTAL_SKIP_ABS_PTS = float(os.environ.get("NBA_TOTAL_SKIP_ABS_PTS", "3.0"))
# Poids Questionable / Day-To-Day (0 = ignorés, 1 = traités comme Out).
NBA_ABSENCE_QUESTIONABLE_WEIGHT = float(os.environ.get("NBA_ABSENCE_QUESTIONABLE_WEIGHT", "0.35"))
# TTL cache disque stats joueurs (jours).
NBA_PLAYER_STATS_CACHE_JOURS = float(os.environ.get("NBA_PLAYER_STATS_CACHE_JOURS", "1"))
# Projection rôle joueur : blend saison N (courante) + N-1 + présaison
# (pattern ratings équipes NBA_BLEND_GP_PLEIN) — un bench N-1 promu starter
# N est capté dès les 1ers matchs / présaison ; un transfert downweight N-1.
NBA_PLAYER_BLEND_GP_PLEIN = float(os.environ.get("NBA_PLAYER_BLEND_GP_PLEIN", "15"))
# Poids max du prior N-1 si le joueur a changé d'équipe (0 = ignorer N-1).
NBA_PLAYER_TEAM_CHANGE_PRIOR = float(os.environ.get("NBA_PLAYER_TEAM_CHANGE_PRIOR", "0.35"))
# Inclure la présaison N dans la projection tant que GP réguliers < blend plein.
NBA_PLAYER_PRESEASON_ACTIF = _env_bool("NBA_PLAYER_PRESEASON_ACTIF", True)
# Poids de la présaison dans le prior « rôle attendu » (vs N-1) à GP réguliers = 0.
NBA_PLAYER_PRESEASON_WEIGHT = float(os.environ.get("NBA_PLAYER_PRESEASON_WEIGHT", "0.55"))
# Prior Basketball-Reference Simple Projection System (SPS, type Marcel) :
# taux de points /36 min, sans MPG — on convertit en PPG via les minutes
# du blend N-1/présaison. Améliore la qualité scoring en début de saison.
NBA_PLAYER_SPS_ACTIF = _env_bool("NBA_PLAYER_SPS_ACTIF", True)
NBA_PLAYER_SPS_WEIGHT = float(os.environ.get("NBA_PLAYER_SPS_WEIGHT", "0.45"))
NBA_PLAYER_SPS_CACHE_JOURS = float(os.environ.get("NBA_PLAYER_SPS_CACHE_JOURS", "7"))
NBA_BREF_SPS_URL = "https://www.basketball-reference.com/friv/projections.cgi"

# Edge minimum (fraction, ex. 0.03 = 3%) ; dynamique = majoré en début de
# saison (échantillon faible = incertitude modèle plus grande), pattern
# NHL_EDGE_DYNAMIQUE_*.
NBA_EDGE_MIN = float(os.environ.get("NBA_EDGE_MIN", "0.03"))
# Edge min dédié SPREAD (BT : CLV SPREAD pire que ML/TOTAL) — 0 = même seuil que NBA_EDGE_MIN.
NBA_EDGE_MIN_SPREAD = float(os.environ.get("NBA_EDGE_MIN_SPREAD", "0.05"))
# Cap : un edge affiché au-dessus est traité comme surconfiance (live 20%+ toxique). 0 = désactivé.
NBA_EDGE_MAX = float(os.environ.get("NBA_EDGE_MAX", "0.18"))
# true = edge vs proba no-vig Shin ; false = vs 1/cote (legacy, mélange value + vig).
NBA_EDGE_NOVIG = _env_bool("NBA_EDGE_NOVIG", True)
NBA_EDGE_DYNAMIQUE_ACTIF = _env_bool("NBA_EDGE_DYNAMIQUE_ACTIF", True)
NBA_EDGE_DYNAMIQUE_EXTRA = float(os.environ.get("NBA_EDGE_DYNAMIQUE_EXTRA", "0.02"))
NBA_EDGE_DYNAMIQUE_GP_PLEIN = float(os.environ.get("NBA_EDGE_DYNAMIQUE_GP_PLEIN", "20"))
# Tolérance (pts) pour matcher une cote de clôture quand la ligne a bougé (CLV approx).
NBA_CLV_LIGNE_TOLERANCE = float(os.environ.get("NBA_CLV_LIGNE_TOLERANCE", "1.5"))
# Écart relatif max |clv-prise|/prise accepté (sinon live blowout / mauvaise close).
# Aligné NHL (~0.45) mais un peu plus strict ; ML encore plus serré (steam live).
NBA_CLV_MAX_DEV_REL = float(os.environ.get("NBA_CLV_MAX_DEV_REL", "0.35"))
NBA_CLV_MAX_DEV_REL_ML = float(os.environ.get("NBA_CLV_MAX_DEV_REL_ML", "0.20"))
# Rejette une close ML si le favori ML ≠ favori spread (même snapshot Pinnacle).
NBA_CLV_COHERENCE_ML_SPREAD = _env_bool("NBA_CLV_COHERENCE_ML_SPREAD", True)
# Snapshot historique Odds API (tip−N) — SECOURS seulement si jamais tracké en pré-tip
# (modèle NHL : close = dernier poll pré-match ; pas d'écrasement d'une bonne close live).
NBA_CLV_HISTORIQUE_ACTIF = _env_bool("NBA_CLV_HISTORIQUE_ACTIF", True)
NBA_CLV_HISTORIQUE_MINUTES = float(os.environ.get("NBA_CLV_HISTORIQUE_MINUTES", "5"))
# Cycle plus court (s) quand des paris EN ATTENTE ont tip dans ≤ cette fenêtre (h).
NBA_CLV_POLL_PROCHE_TIP_H = float(os.environ.get("NBA_CLV_POLL_PROCHE_TIP_H", "3"))
NBA_CLV_POLL_PROCHE_TIP_S = float(os.environ.get("NBA_CLV_POLL_PROCHE_TIP_S", "300"))
# État pré-tip pour maj CLV (miroir NHL FUT/PRE → normalisé en PRE).
ETATS_MATCH_CLV_NBA = frozenset({"PRE"})

# Marchés joués : SPREAD = handicap asiatique, TOTAL = over/under.
# ML est abandonné (redondant avec l'AH) même si l'env le liste encore.
_NBA_MARCHES_DEMANDES = {
    m.strip().upper() for m in os.environ.get("NBA_MARCHES_ACTIFS", "SPREAD,TOTAL").split(",") if m.strip()
}
NBA_ML_DEMANDE_IGNORE = "ML" in _NBA_MARCHES_DEMANDES
NBA_MARCHES_ACTIFS = {m for m in _NBA_MARCHES_DEMANDES if m in ("SPREAD", "TOTAL")}

# Kelly fractionnel + cap % bankroll (pattern NHL_KELLY_FRACTION / NHL_MISE_MAX_PCT).
NBA_KELLY_FRACTION = float(os.environ.get("NBA_KELLY_FRACTION", "0.25"))
NBA_MISE_MAX_PCT = float(os.environ.get("NBA_MISE_MAX_PCT", "2"))

# Shrinkage modèle↔marché (confiance croissante avec le volume de données
# saison, pattern NHL_MODEL_TRUST_MIN/MAX/GP_PLEIN) — le reste du poids va
# à la probabilité no-vig Pinnacle (Shin 2-way).
NBA_MARCHE_SHRINK_ACTIF = _env_bool("NBA_MARCHE_SHRINK_ACTIF", True)
NBA_MODEL_TRUST_MIN = float(os.environ.get("NBA_MODEL_TRUST_MIN", "0.30"))
NBA_MODEL_TRUST_MAX = float(os.environ.get("NBA_MODEL_TRUST_MAX", "0.40"))
NBA_MODEL_TRUST_GP_PLEIN = float(os.environ.get("NBA_MODEL_TRUST_GP_PLEIN", "20"))

# Incertitude : élargit sigma quand GP faible ou absences lourdes (cible sd_diff live ~16-18).
NBA_SIGMA_UNCERTAINTY_ACTIF = _env_bool("NBA_SIGMA_UNCERTAINTY_ACTIF", True)
NBA_SIGMA_GP_EXTRA = float(os.environ.get("NBA_SIGMA_GP_EXTRA", "0.18"))
NBA_SIGMA_ABS_PER_PT = float(os.environ.get("NBA_SIGMA_ABS_PER_PT", "0.012"))
# Plancher sd_diff (marge) — live résiduel ~17.8 vs modèle ~14. 0 = désactivé.
NBA_SD_DIFF_MIN = float(os.environ.get("NBA_SD_DIFF_MIN", "16.0"))
# Recalage scoring / pace sur les N derniers jours PIT (0 = désactivé).
NBA_SCORING_RECENT_JOURS = int(os.environ.get("NBA_SCORING_RECENT_JOURS", "14"))
# Calibration Platt par marché (fichier nba_calib_platt.json, fit holdout).
NBA_CALIB_PLATT_ACTIF = _env_bool("NBA_CALIB_PLATT_ACTIF", True)
NBA_CALIB_PLATT_FILE = os.environ.get("NBA_CALIB_PLATT_FILE", "nba_calib_platt.json")
# Line movement Pinnacle (pattern NHL).
NBA_LINE_MOVE_ACTIF = _env_bool("NBA_LINE_MOVE_ACTIF", True)
NBA_LINE_MIN_AGE_MIN = float(os.environ.get("NBA_LINE_MIN_AGE_MIN", "45"))
NBA_LINE_MAX_SNAPSHOTS = int(os.environ.get("NBA_LINE_MAX_SNAPSHOTS", "48"))
NBA_LINE_STEAM_WARN_PCT = float(os.environ.get("NBA_LINE_STEAM_WARN_PCT", "0.025"))
NBA_LINE_STEAM_BLOCK_PCT = float(os.environ.get("NBA_LINE_STEAM_BLOCK_PCT", "0.05"))
NBA_LINE_STEAM_EDGE_EXTRA = float(os.environ.get("NBA_LINE_STEAM_EDGE_EXTRA", "0.015"))
# Kalshi lecture seule (comparaison, aucun pari).
NBA_KALSHI_ACTIF = _env_bool("NBA_KALSHI_ACTIF", True)
NBA_KALSHI_SERIE = os.environ.get("NBA_KALSHI_SERIE", "KXNBAGAME")
# Watchdog ops (cache PIT, B2B, mu total, Brier/CLV).
NBA_WATCHDOG_ACTIF = _env_bool("NBA_WATCHDOG_ACTIF", True)

# Paper trading — cette saison, aucune mise réelle (voir règle nba-paper-trading).
NBA_DRY_RUN = _env_bool("NBA_DRY_RUN", True)
# true = jusqu'à 1 pari / marché / match (meilleur edge SPREAD, TOTAL) ;
# false = un seul pari global (max-edge du match).
NBA_TOUS_CANDIDATS_ACTIF = _env_bool("NBA_TOUS_CANDIDATS_ACTIF", False)
NBA_BANKROLL = float(os.environ.get("NBA_BANKROLL", "1000.0"))
NBA_ODDS_QUOTA_ALERT = int(os.environ.get("NBA_ODDS_QUOTA_ALERT", "100"))
# Inclure Odds API `basketball_nba_preseason` — false en saison régulière.
NBA_ODDS_INCLUDE_PRESEASON = _env_bool("NBA_ODDS_INCLUDE_PRESEASON", False)
# Fiche projection (score, écart, total) publiée pour le dashboard.
NBA_FICHE_ACTIF = _env_bool("NBA_FICHE_ACTIF", True)
# Monte Carlo scores entiers + prolongation. Les probas spread/total live en sortent.
NBA_SIM_ACTIF = _env_bool("NBA_SIM_ACTIF", True)
NBA_SIM_N = int(os.environ.get("NBA_SIM_N", "100000"))

PA_DATA_DIR = "/home/chienblanc/data"
JOURNAL_NOM_NBA = "journal_trading_nba.csv"
_MEMOIRE_NOM_NBA = "alertes_nba_envoyees.txt"
_LOCK_NOM_NBA = "nba_sniper.lock"
FICHIER_JOURNAL_NBA = (
    os.path.join(PA_DATA_DIR, JOURNAL_NOM_NBA) if os.path.isdir(PA_DATA_DIR) else JOURNAL_NOM_NBA
)
SKIPS_NOM_NBA = "journal_skips_nba.csv"
FICHIER_SKIPS_NBA = chemin_skips(SKIPS_NOM_NBA)
# Mémoire + lock dans le même dossier que le journal (partagés entre Always-on).
_DIR_RUNTIME_NBA = PA_DATA_DIR if os.path.isdir(PA_DATA_DIR) else os.path.abspath(".")
FICHIER_MEMOIRE_NBA = os.path.join(_DIR_RUNTIME_NBA, _MEMOIRE_NOM_NBA)
FICHIER_LOCK_NBA = os.path.join(_DIR_RUNTIME_NBA, _LOCK_NOM_NBA)
# Marchés réservés dans le cycle courant (anti double-prise intra-processus).
_marches_reserves_cycle_nba: set[str] = set()
_lock_fd_nba = None
JOURNAL_COLONNES_NBA = [
    "Date", "ID_Match", "Exterieur", "Domicile", "Pari",
    "Vraie_Cote_Bot", "Cote_Prise", "Cote_CLV",
    "Mu_Ext", "Mu_Dom", "Edge(%)", "Risque(%)", "Mise_€",
    "Statut", "P&L", "B2B_Ext", "B2B_Dom", "Confiance_Kelly",
    "Lineups_Confirmes", "Impact_Abs_Ext", "Impact_Abs_Dom", "Absences",
    # OUI = close Pinnacle capturée (live ou historique) — même si = prise (marché plat)
    "CLV_OK",
    "Mu_Ext_Raw", "Mu_Dom_Raw", "Ligne_Spread", "Ligne_Total", "Move_Pct",
]

# Mapping tricode nba.com -> nom complet Odds API (basketball_nba, régions eu/us).
NBA_TEAMS_MAPPING = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
# Variantes de noms observées côté Odds API (regions eu/us confondues).
_NBA_ODDS_ALIASES = {
    "LAC": ["Los Angeles Clippers"],
}
_odds_quota_state_nba = {"derniere_alerte": None}

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
NBA_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "nba")
_schedule_join_miss_nba: set[str] = set()
_watchdog_ops_last_nba: dict[str, datetime] = {}
_platt_cache_nba: dict | None = None
_line_move_logue_nba = False
FICHIER_ODDS_HISTORY_NBA = os.path.join(NBA_DATA_DIR, "odds_history_nba.json")
FICHIER_KALSHI_COMPARE_NBA = os.path.join(NBA_DATA_DIR, "kalshi_compare_nba.json")
PROJECTIONS_NOM_NBA = "projections_nba.json"
FICHIER_PROJECTIONS_NBA = (
    os.path.join(PA_DATA_DIR, PROJECTIONS_NOM_NBA)
    if os.path.isdir(PA_DATA_DIR)
    else os.path.join(NBA_DATA_DIR, PROJECTIONS_NOM_NBA)
)

# GAME_ID nba.com : 001 preseason, 002 saison régulière, 003 all-star,
# 004 playoffs, 005 play-in. Ratings/PIT = régulière uniquement ; le live
# paper peut aussi scorer la présaison (Odds `basketball_nba_preseason`).
GAME_ID_PREFIX_REGULAR = "002"
GAME_ID_PREFIX_PRESEASON = "001"

# Saisons COVID atypiques à marquer/filtrer (option) — bulle 2019-20 (finie le
# 14/08/2020) et saison 2020-21 raccourcie à 72 matchs (début 22/12/2020).
NBA_SAISONS_COVID = {2020, 2021}

_pit_index_memo = {}
# Cache dédié fin-de-saison (prior N-1) — indépendant de `_pit_index_memo`
# (sinon `stats_fin_saison_nba(N-1)` reconstruit l'index à chaque match du
# walk-forward / --tune, ~10× plus lent).
_fin_saison_memo: dict = {}


def is_saison_covid(season_year):
    """True si `season_year` (convention année de fin) désigne 2019-20 ou 2020-21."""
    return season_year in NBA_SAISONS_COVID


def _nba_season_str(season_year=None):
    """Convertit l'année de fin de saison (ex. 2027) en format nba_api 'YYYY-YY'
    (ex. '2026-27')."""
    if season_year is None:
        season_year = NBA_SEASON
    debut = season_year - 1
    return f"{debut}-{str(season_year)[-2:]}"


# ==========================================
# 1. APPELS API AVEC RETRY/BACKOFF
# ==========================================
def _nba_api_call(endpoint_cls, label, timeout=None, max_retries=None, **kwargs):
    """Instancie un endpoint nba_api (stats.nba.com) avec retry/backoff.

    Aucun rate-limit dur observé sur les appels bulk répétés (cache CDN côté
    serveur), mais des timeouts transitoires ponctuels sur certains endpoints
    lourds (ScoreboardV3, ScheduleLeagueV2) qui se résolvent au retry suivant.
    """
    max_retries = max_retries or NBA_API_MAX_RETRIES
    timeout = timeout or NBA_API_TIMEOUT
    derniere_erreur = None
    for tentative in range(1, max_retries + 1):
        try:
            return endpoint_cls(timeout=timeout, **kwargs)
        except Exception as e:
            derniere_erreur = e
            if tentative < max_retries:
                attente = NBA_API_RETRY_BACKOFF * tentative
                log_nba(
                    f"⚠️ {label} — tentative {tentative}/{max_retries} échouée "
                    f"({type(e).__name__}: {e}), retry dans {attente:.0f}s",
                    level="warning",
                )
                time.sleep(attente)
    log_nba(f"❌ {label} — échec après {max_retries} tentatives : {derniere_erreur}", level="error")
    return None


def _resultset_vers_dicts(payload, index=0):
    """Convertit le dict brut nba_api (resultSets[i].headers/rowSet) en liste
    de dicts — évite la dépendance pandas dans la logique du bot (nba_api
    l'installe déjà en transitif pour get_data_frames(), mais on n'en a pas
    besoin ici)."""
    result_sets = payload.get("resultSets") or payload.get("resultSet") or []
    if isinstance(result_sets, dict):
        result_sets = [result_sets]
    if not result_sets or index >= len(result_sets):
        return []
    rs = result_sets[index]
    headers = rs.get("headers", [])
    rows = rs.get("rowSet", [])
    return [dict(zip(headers, row)) for row in rows]


# ==========================================
# 2. CACHE DISQUE (data/nba/) — permanent si saison terminée, TTL sinon
# ==========================================
def _cache_est_frais(chemin, season_year, ttl_jours=None):
    if not os.path.exists(chemin):
        return False
    if season_year < NBA_SEASON and ttl_jours is None:
        return True
    age_jours = (time.time() - os.path.getmtime(chemin)) / 86400
    limite = NBA_PIT_CACHE_JOURS if ttl_jours is None else float(ttl_jours)
    return age_jours < limite


def _lire_cache_disque(chemin):
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _ecrire_cache_disque(chemin, data):
    try:
        os.makedirs(NBA_DATA_DIR, exist_ok=True)
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError as e:
        log_nba(f"⚠️ écriture cache {chemin} échouée : {e}", level="warning")


def _mesure_slug(measure_type):
    return measure_type.lower().replace(" ", "")


# ==========================================
# 3. COLLECTE BULK PAR SAISON (team game logs)
# ==========================================
def _fetch_team_game_logs(season_year, measure_type, force=False):
    """1 appel bulk nba_api par (saison, measure_type) → liste de dicts
    (1 ligne/match/équipe). Cache disque JSON permanent (saison terminée) ou
    TTL `NBA_PIT_CACHE_JOURS` (saison en cours)."""
    season_str = _nba_season_str(season_year)
    chemin = os.path.join(
        NBA_DATA_DIR, f"team_game_logs_{season_str}_{_mesure_slug(measure_type)}.json"
    )
    if not force and _cache_est_frais(chemin, season_year):
        cache = _lire_cache_disque(chemin)
        if cache is not None:
            return cache

    resultat = _nba_api_call(
        teamgamelogs.TeamGameLogs,
        label=f"teamgamelogs {measure_type} {season_str}",
        season_nullable=season_str,
        season_type_nullable="Regular Season",
        measure_type_player_game_logs_nullable=measure_type,
    )
    if resultat is None:
        cache = _lire_cache_disque(chemin)
        if cache is not None:
            log_nba(
                f"ℹ️ teamgamelogs {measure_type} {season_str} — repli sur cache disque (expiré)",
                level="warning",
            )
            return cache
        return []

    try:
        lignes = _resultset_vers_dicts(resultat.get_dict())
    except Exception as e:
        log_nba(f"⚠️ teamgamelogs {measure_type} {season_str} — parsing échoué : {e}", level="warning")
        return []

    lignes = [
        l for l in lignes
        if l.get("AVAILABLE_FLAG", 1) in (1, 1.0)
        and str(l.get("GAME_ID", "")).startswith(GAME_ID_PREFIX_REGULAR)
    ]
    _ecrire_cache_disque(chemin, lignes)
    return lignes


def _extraire_domicile(matchup):
    """'OKC vs. DAL' → True (domicile) ; 'OKC @ DAL' → False."""
    return " vs. " in (matchup or "")


def _extraire_adversaire(matchup):
    if not matchup:
        return ""
    sep = " vs. " if " vs. " in matchup else " @ "
    parts = matchup.split(sep)
    return parts[1].strip() if len(parts) == 2 else ""


def _fusionner_logs_saison(season_year, force=False):
    """Fusionne Base + Advanced + Four Factors → 1 enregistrement complet par
    (match, équipe), avec le score adverse (2e ligne du même GAME_ID).

    ⚠️ Normalisation de date critique : `GAME_DATE` (teamgamelogs, convention
    NBA « jour Eastern ») NE correspond PAS à `date_utc` (`ScheduleLeagueV2`,
    UTC) pour ~78% des matchs — tout tip-off ≥ ~19h ET bascule déjà sur le
    jour UTC suivant (vérifié empiriquement : 77.7% de mismatch saison
    2023-24). Sans réalignement, le filtre walk-forward `date < date_ref`
    (utilisé partout dans le moteur avec `date_ref` = `date_utc`) incluait le
    match lui-même comme « passé » pour la majorité des matchs — fuite de
    look-ahead critique (le modèle voyait son propre score final). On
    réaligne donc chaque date de boxscore sur `date_utc` via un join game_id
    -> schedule (même base que `date_ref` partout ailleurs dans le moteur)."""
    base = _fetch_team_game_logs(season_year, "Base", force=force)
    if not base:
        return []
    advanced = _fetch_team_game_logs(season_year, "Advanced", force=force)
    four_factors = _fetch_team_game_logs(season_year, "Four Factors", force=force)

    schedule = fetch_saison_schedule(season_year=season_year, force=force)
    date_utc_par_game = {
        str(m["game_id"]): str(m.get("date_utc") or "")[:10] for m in schedule if m.get("game_id")
    }
    if not schedule:
        log_nba(
            f"⚠️ Schedule saison {season_year} vide — dates boxscore GAME_DATE (Eastern) "
            "sans réalignement UTC ; flags B2B / walk-forward potentiellement faux.",
            level="warning",
        )

    adv_par_cle = {(l.get("GAME_ID"), l.get("TEAM_ID")): l for l in advanced}
    ff_par_cle = {(l.get("GAME_ID"), l.get("TEAM_ID")): l for l in four_factors}

    par_match = {}
    for ligne in base:
        par_match.setdefault(ligne.get("GAME_ID"), []).append(ligne)

    records = []
    for ligne in base:
        game_id = ligne.get("GAME_ID")
        team_id = ligne.get("TEAM_ID")
        adversaires = [l for l in par_match.get(game_id, []) if l.get("TEAM_ID") != team_id]
        if len(adversaires) != 1:
            continue  # match incomplet (ligne équipe adverse manquante) → ignoré
        opp = adversaires[0]
        adv = adv_par_cle.get((game_id, team_id), {})
        ff = ff_par_cle.get((game_id, team_id), {})
        matchup = ligne.get("MATCHUP") or ""
        date_boxscore = (ligne.get("GAME_DATE") or "")[:10]
        gid_key = str(game_id or "")
        date_utc = date_utc_par_game.get(gid_key) or date_utc_par_game.get(game_id)
        if not date_utc:
            _schedule_join_miss_nba.add(gid_key or "?")
        date_norm = (date_utc or date_boxscore or "")[:10]
        records.append({
            "season": season_year,
            "game_id": game_id,
            "team_id": team_id,
            "team": ligne.get("TEAM_ABBREVIATION"),
            "date": date_norm,
            "domicile": _extraire_domicile(matchup),
            "opponent": _extraire_adversaire(matchup) or opp.get("TEAM_ABBREVIATION"),
            "pts": ligne.get("PTS"),
            "pts_adv": opp.get("PTS"),
            "poss": adv.get("POSS"),
            "off_rating": adv.get("OFF_RATING"),
            "def_rating": adv.get("DEF_RATING"),
            "pace": adv.get("PACE"),
            "efg_pct": ff.get("EFG_PCT"),
            "fta_rate": ff.get("FTA_RATE"),
            "tov_pct": ff.get("TM_TOV_PCT"),
            "oreb_pct": ff.get("OREB_PCT"),
            "opp_efg_pct": ff.get("OPP_EFG_PCT"),
            "opp_fta_rate": ff.get("OPP_FTA_RATE"),
            "opp_tov_pct": ff.get("OPP_TOV_PCT"),
            "opp_oreb_pct": ff.get("OPP_OREB_PCT"),
        })
    if _schedule_join_miss_nba:
        n_miss = len(_schedule_join_miss_nba)
        log_nba(
            f"⚠️ Join schedule UTC manquant pour {n_miss} game_id "
            f"(repli GAME_DATE Eastern) — ex. {next(iter(_schedule_join_miss_nba))}",
            level="warning",
        )
        _schedule_join_miss_nba.clear()
    return records


# ==========================================
# 4. INDEX PIT WALK-FORWARD (cumul pondéré possessions, sans look-ahead)
# ==========================================
def _cumul_vers_stats_equipe_nba(cumul):
    """Convertit les cumuls pré-match en stats moyennes pondérées par
    possessions. `games_played == 0` (aucun match encore joué) → None partout,
    laissé au moteur de rating (phase ultérieure) de gérer le défaut/prior."""
    gp = cumul["gp"]
    poss = cumul["poss"]
    if gp <= 0 or poss <= 0:
        return {
            "games_played": 0,
            "off_rating": None,
            "def_rating": None,
            "pace": None,
            "efg_pct": None,
            "fta_rate": None,
            "tov_pct": None,
            "oreb_pct": None,
            "opp_efg_pct": None,
            "opp_fta_rate": None,
            "opp_tov_pct": None,
            "opp_oreb_pct": None,
        }
    return {
        "games_played": gp,
        "off_rating": round(cumul["off_num"] / poss, 3),
        "def_rating": round(cumul["def_num"] / poss, 3),
        "pace": round(cumul["pace_num"] / gp, 3),
        "efg_pct": round(cumul["efg_num"] / poss, 4),
        "fta_rate": round(cumul["fta_num"] / poss, 4),
        "tov_pct": round(cumul["tov_num"] / poss, 4),
        "oreb_pct": round(cumul["oreb_num"] / poss, 4),
        "opp_efg_pct": round(cumul["opp_efg_num"] / poss, 4),
        "opp_fta_rate": round(cumul["opp_fta_num"] / poss, 4),
        "opp_tov_pct": round(cumul["opp_tov_num"] / poss, 4),
        "opp_oreb_pct": round(cumul["opp_oreb_num"] / poss, 4),
    }


def _construire_index_saison(records):
    """Regroupe les enregistrements d'UNE saison par équipe, trie
    chronologiquement, puis calcule pour chaque match le snapshot cumulé
    strictement AVANT ce match (walk-forward, pattern identique au PIT
    MoneyPuck NHL — le cumul repart de 0 GP au 1er match de la saison, il n'y
    a pas de mélange avec une saison antérieure ici).

    Retourne `(snapshots_par_equipe, finaux_par_equipe)` : `finaux_par_equipe`
    est le cumul complet en fin de saison (tous les matchs inclus), utile
    comme prior « saison N-1 » pour le blend/shrinkage début de saison
    suivante (pattern `teams_n1` du NHL) — calculé par la phase moteur
    (hors scope collecte), voir `stats_fin_saison_nba`.
    """
    par_equipe = {}
    for r in records:
        if r.get("poss") is None or r.get("off_rating") is None:
            continue  # ligne Advanced/Four Factors manquante → ignorée
        par_equipe.setdefault(r["team"], []).append(r)

    snapshots_par_equipe = {}
    finaux_par_equipe = {}
    for team, games in par_equipe.items():
        games.sort(key=lambda g: (g["date"], g["game_id"]))
        cumul = {
            "gp": 0, "poss": 0.0,
            "off_num": 0.0, "def_num": 0.0, "pace_num": 0.0,
            "efg_num": 0.0, "fta_num": 0.0, "tov_num": 0.0, "oreb_num": 0.0,
            "opp_efg_num": 0.0, "opp_fta_num": 0.0, "opp_tov_num": 0.0, "opp_oreb_num": 0.0,
        }
        snapshots = []
        for g in games:
            snapshots.append({
                "date": g["date"],
                "game_id": g["game_id"],
                "season": g["season"],
                "opponent": g["opponent"],
                "domicile": g["domicile"],
                "pts": g["pts"],
                "pts_adv": g["pts_adv"],
                "stats": _cumul_vers_stats_equipe_nba(cumul),
            })
            poss = float(g["poss"] or 0)
            cumul["gp"] += 1
            cumul["poss"] += poss
            cumul["off_num"] += float(g["off_rating"] or 0) * poss
            cumul["def_num"] += float(g["def_rating"] or 0) * poss
            cumul["pace_num"] += float(g["pace"] or 0)
            cumul["efg_num"] += float(g["efg_pct"] or 0) * poss
            cumul["fta_num"] += float(g["fta_rate"] or 0) * poss
            cumul["tov_num"] += float(g["tov_pct"] or 0) * poss
            cumul["oreb_num"] += float(g["oreb_pct"] or 0) * poss
            cumul["opp_efg_num"] += float(g["opp_efg_pct"] or 0) * poss
            cumul["opp_fta_num"] += float(g["opp_fta_rate"] or 0) * poss
            cumul["opp_tov_num"] += float(g["opp_tov_pct"] or 0) * poss
            cumul["opp_oreb_num"] += float(g["opp_oreb_pct"] or 0) * poss
        snapshots_par_equipe[team] = snapshots
        finaux_par_equipe[team] = _cumul_vers_stats_equipe_nba(cumul)
    return snapshots_par_equipe, finaux_par_equipe


def construire_index_pit_nba(season_year=None, force=False):
    """
    Construit l'index PIT (point-in-time, sans look-ahead) d'UNE saison
    régulière : pour chaque équipe, la liste chronologique des snapshots
    pré-match (OFF/DEF rating, pace, Four Factors cumulés pondérés par
    possessions, strictement avant chaque match, cumul repartant de 0 GP au
    1er match de la saison).

    Le blend avec la saison précédente (prior N-1, décroissance temporelle,
    `n_prior`) est délégué à la phase moteur mathématique (hors scope
    collecte) ; utiliser `stats_fin_saison_nba(season_year - 1)` comme
    référence de fin de saison précédente.

    Cache mémoire (process) + cache disque par saison (`_fetch_team_game_logs`,
    permanent si saison terminée, TTL `NBA_PIT_CACHE_JOURS` sinon).
    """
    global _pit_index_memo
    if season_year is None:
        season_year = NBA_SEASON

    if not force and _pit_index_memo.get("season") == season_year:
        return _pit_index_memo["index"]

    records = _fusionner_logs_saison(season_year, force=force)
    if not records:
        log_nba(f"⚠️ nba_api — aucune donnée saison {_nba_season_str(season_year)}", level="warning")
        return _pit_index_memo.get("index") or {}

    index, finaux = _construire_index_saison(records)
    _pit_index_memo = {"season": season_year, "index": index, "finaux": finaux}

    nb_snapshots = sum(len(v) for v in index.values())
    log_nba(
        f"📅 Index PIT NBA construit — {len(index)} équipes, {nb_snapshots} snapshots "
        f"(saison {_nba_season_str(season_year)})"
    )
    return index


def stats_fin_saison_nba(season_year, force=False):
    """Cumul complet (stats moyennes pondérées par possessions sur
    l'intégralité de la saison régulière `season_year`) par équipe — sert de
    prior « saison N-1 » pour le blend début de saison suivante (pattern
    `teams_n1` du NHL), à utiliser par la phase moteur mathématique."""
    global _pit_index_memo, _fin_saison_memo
    if not force and season_year in _fin_saison_memo:
        return _fin_saison_memo[season_year]
    if not force and _pit_index_memo.get("season") == season_year and "finaux" in _pit_index_memo:
        _fin_saison_memo[season_year] = _pit_index_memo["finaux"]
        return _pit_index_memo["finaux"]

    records = _fusionner_logs_saison(season_year, force=force)
    if not records:
        return {}
    _snapshots, finaux = _construire_index_saison(records)
    _fin_saison_memo[season_year] = finaux
    return finaux


def _invalider_pit_index_memo():
    global _pit_index_memo, _fin_saison_memo, _sos_snap_cache, _sos_fin_saison_cache
    _pit_index_memo = {}
    _fin_saison_memo = {}
    _sos_snap_cache = {}
    _sos_fin_saison_cache = {}


# ==========================================
# 5. CALENDRIER / LIVE (schedule + scoreboard du jour)
# ==========================================
def fetch_saison_schedule(season_year=None, force=False):
    """Calendrier complet saison régulière (ScheduleLeagueV2) : dates/heures
    UTC de tip-off + résultats si le match est terminé. 1 appel bulk, cache
    disque (permanent si saison terminée, TTL sinon)."""
    season_year = season_year or NBA_SEASON
    season_str = _nba_season_str(season_year)
    chemin = os.path.join(NBA_DATA_DIR, f"schedule_{season_str}.json")
    if not force and _cache_est_frais(chemin, season_year):
        cache = _lire_cache_disque(chemin)
        if cache is not None:
            return cache

    resultat = _nba_api_call(
        scheduleleaguev2.ScheduleLeagueV2,
        label=f"scheduleleaguev2 {season_str}",
        timeout=max(NBA_API_TIMEOUT, 45),
        season=season_str,
    )
    if resultat is None:
        cache = _lire_cache_disque(chemin)
        if cache is not None:
            log_nba(f"ℹ️ schedule {season_str} — repli sur cache disque (expiré)", level="warning")
            return cache
        return []

    try:
        payload = resultat.get_dict()
        dates = payload.get("leagueSchedule", {}).get("gameDates", [])
    except Exception as e:
        log_nba(f"⚠️ schedule {season_str} — parsing échoué : {e}", level="warning")
        return []

    matchs = []
    for jour in dates:
        for g in jour.get("games", []):
            game_id = g.get("gameId", "")
            if not game_id.startswith(GAME_ID_PREFIX_REGULAR):
                continue
            home = g.get("homeTeam", {})
            away = g.get("awayTeam", {})
            matchs.append({
                "game_id": game_id,
                "date_utc": g.get("gameDateTimeUTC"),
                "statut": g.get("gameStatusText"),
                "domicile": home.get("teamTricode"),
                "exterieur": away.get("teamTricode"),
                "score_domicile": home.get("score"),
                "score_exterieur": away.get("score"),
            })

    _ecrire_cache_disque(chemin, matchs)
    return matchs


def fetch_live_scoreboard():
    """Programme + scores du jour (module live nba_api, cdn.nba.com).
    Retourne une liste vide (sans lever d'exception) hors saison ou en cas de
    réponse vide/JSON invalide — comportement confirmé en exploration (aucun
    match programmé ne renvoie pas un JSON valide côté cdn.nba.com)."""
    try:
        r = live_scoreboard.ScoreBoard()
        d = r.get_dict()
    except Exception as e:
        log_nba(
            f"ℹ️ live scoreboard indisponible (normal hors saison) : {type(e).__name__}: {e}",
            level="info",
        )
        return []

    jeux = d.get("scoreboard", {}).get("games", [])
    matchs = []
    for g in jeux:
        home = g.get("homeTeam", {})
        away = g.get("awayTeam", {})
        matchs.append({
            "game_id": g.get("gameId"),
            "date_utc": g.get("gameTimeUTC"),
            "statut": g.get("gameStatusText"),
            # 1=scheduled, 2=in progress, 3=final (cdn.nba.com) — gel CLV style NHL
            "game_status": g.get("gameStatus"),
            "domicile": home.get("teamTricode"),
            "exterieur": away.get("teamTricode"),
            "score_domicile": home.get("score"),
            "score_exterieur": away.get("score"),
        })
    return matchs


# ==========================================
# 5b. LINEUPS / ABSENCES (ESPN) — gate + proxy impact stars (LIVE ONLY)
# ==========================================
#
# Pattern NHL_ATTENDRE_GARDIENS_CONFIRMES : aucun pari tant que la source
# lineups/injuries n'est pas « prête ». Ajustement mu pour joueurs absents
# via minutes × surplus PPG (LeagueDashPlayerStats). Pas de parité backtest
# historique (pas d'archives ESPN PIT dans v1) — documenté comme limite.

_ESPN_ABBREV_TO_NBA = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS",
    "UTAH": "UTA", "UT": "UTA", "WSH": "WAS", "PHO": "PHX",
}
_ABSENT_STATUSES = {"OUT", "DOUBTFUL", "SUSPENDED"}
_QUESTIONABLE_STATUSES = {"QUESTIONABLE", "DAY-TO-DAY", "DAY TO DAY", "GTD"}

_espn_scoreboard_cache: dict = {}  # date_key -> list events summary
_player_stats_memo: dict | None = None
_rotowire_lineups_cache: dict = {"ts": 0.0, "by_match": {}}
ROTOWIRE_NBA_LINEUPS_URL = "https://www.rotowire.com/basketball/nba-lineups.php"


def _espn_abbrev_to_nba(abbrev):
    ab = (abbrev or "").strip().upper()
    return _ESPN_ABBREV_TO_NBA.get(ab, ab)


def _norm_player_name(nom):
    return re.sub(r"[^a-z0-9]", "", (nom or "").lower())


def _fetch_espn_nba_scoreboard(date_str=None):
    """Scoreboard ESPN NBA du jour (ou `YYYYMMDD`). Cache mémoire courte."""
    key = date_str or "now"
    if key in _espn_scoreboard_cache:
        return _espn_scoreboard_cache[key]
    params = {}
    if date_str:
        params["dates"] = date_str.replace("-", "")
    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params=params or None,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code != 200:
            log_nba(f"⚠️ ESPN scoreboard NBA HTTP {r.status_code}", level="warning")
            _espn_scoreboard_cache[key] = []
            return []
        events = r.json().get("events") or []
        _espn_scoreboard_cache[key] = events
        return events
    except Exception as e:
        log_nba(f"⚠️ ESPN scoreboard NBA : {type(e).__name__}: {e}", level="warning")
        _espn_scoreboard_cache[key] = []
        return []


def _trouver_event_espn(home, away, date_utc=None):
    """Retrouve l'event ESPN pour `away @ home` (tricodes nba.com)."""
    dates_try = []
    if date_utc:
        tip = _parse_utc_nba(date_utc)
        if tip:
            # Scoreboard ESPN indexe souvent en calendrier US ET
            et = tip - timedelta(hours=4)
            dates_try.append(et.strftime("%Y%m%d"))
            dates_try.append(tip.strftime("%Y%m%d"))
    dates_try.append(None)  # « now »
    home_u, away_u = (home or "").upper(), (away or "").upper()
    for d in dates_try:
        for ev in _fetch_espn_nba_scoreboard(d):
            comps = (ev.get("competitions") or [None])[0] or {}
            tricodes = {}
            for c in comps.get("competitors") or []:
                tri = _espn_abbrev_to_nba((c.get("team") or {}).get("abbreviation"))
                tricodes[c.get("homeAway")] = tri
            if tricodes.get("home") == home_u and tricodes.get("away") == away_u:
                return ev
    return None


def _parse_rotowire_side_list(ul_html: str) -> dict:
    """Parse une liste Rotowire (visit/home) → status + starters + outs."""
    status = "unknown"
    if re.search(r"lineup__status\s+is-confirmed", ul_html, re.I):
        status = "confirmed"
    elif re.search(r"lineup__status\s+is-expected", ul_html, re.I):
        status = "expected"
    starters = []
    for m in re.finditer(
        r'lineup__player(?![^>]*\bhide\b)[^>]*>.*?<a[^>]*title="([^"]+)"',
        ul_html,
        flags=re.I | re.S,
    ):
        nom = (m.group(1) or "").strip()
        if nom and nom not in starters:
            starters.append(nom)
        if len(starters) >= 5:
            break
    outs = []
    for m in re.finditer(
        r'<a[^>]*title="([^"]+)"[^>]*>[^<]*</a>\s*<span class="lineup__inj">\s*([^<]+)',
        ul_html,
        flags=re.I | re.S,
    ):
        nom, inj = (m.group(1) or "").strip(), (m.group(2) or "").strip().upper()
        if nom and inj:
            outs.append((nom, inj))
    return {"status": status, "starters": starters[:5], "outs": outs}


def fetch_rotowire_lineups_nba(force=False) -> dict:
    """Page Rotowire NBA lineups (1 HTTP) → ``{(home, away): info}``.

    Status par côté : ``confirmed`` / ``expected``. Starters + Outs « May not play ».
    Cache TTL ``NBA_LINEUP_ROTOWIRE_TTL_S`` (défaut 90 s).
    """
    global _rotowire_lineups_cache
    now = time.time()
    if (
        not force
        and _rotowire_lineups_cache.get("by_match")
        and (now - float(_rotowire_lineups_cache.get("ts") or 0)) < max(NBA_LINEUP_ROTOWIRE_TTL_S, 15.0)
    ):
        return _rotowire_lineups_cache["by_match"]
    by_match: dict = {}
    if not NBA_LINEUP_ROTOWIRE_ACTIF:
        _rotowire_lineups_cache = {"ts": now, "by_match": by_match}
        return by_match
    try:
        r = requests.get(
            ROTOWIRE_NBA_LINEUPS_URL,
            timeout=25,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code != 200:
            log_nba(f"⚠️ Rotowire lineups HTTP {r.status_code}", level="warning")
            return _rotowire_lineups_cache.get("by_match") or {}
        html = r.text or ""
    except Exception as e:
        log_nba(f"⚠️ Rotowire lineups : {type(e).__name__}: {e}", level="warning")
        return _rotowire_lineups_cache.get("by_match") or {}

    for chunk in re.split(r'class="lineup is-nba"', html)[1:]:
        abbrs = re.findall(r'lineup__abbr">\s*([A-Z]{2,3})\s*<', chunk)
        if len(abbrs) < 2:
            continue
        away = _espn_abbrev_to_nba(abbrs[0])
        home = _espn_abbrev_to_nba(abbrs[1])
        visit_m = re.search(
            r'class="lineup__list is-visit"(.*?)class="lineup__list is-home"',
            chunk,
            flags=re.I | re.S,
        )
        home_m = re.search(
            r'class="lineup__list is-home"(.*?)(?:class="lineup__bottom"|$)',
            chunk,
            flags=re.I | re.S,
        )
        side_a = _parse_rotowire_side_list(visit_m.group(1) if visit_m else "")
        side_h = _parse_rotowire_side_list(home_m.group(1) if home_m else "")
        by_match[(home, away)] = {
            "home": home,
            "away": away,
            "status_home": side_h["status"],
            "status_away": side_a["status"],
            "starters_home": side_h["starters"],
            "starters_away": side_a["starters"],
            "outs_home": side_h["outs"],
            "outs_away": side_a["outs"],
        }
    _rotowire_lineups_cache = {"ts": now, "by_match": by_match}
    if by_match:
        n_conf = sum(
            1 for v in by_match.values()
            if v.get("status_home") == "confirmed" and v.get("status_away") == "confirmed"
        )
        log_nba(f"📋 Rotowire lineups : {len(by_match)} match(s), {n_conf} confirmed des 2 côtés")
    return by_match


def fetch_espn_lineups_injuries_nba(home, away, date_utc=None):
    """Injury report + starters ESPN (boxscore souvent vide en pré-tip)."""
    out = {
        "fetch_ok": False,
        "event_id": None,
        "injuries_fetched": False,
        "starters_home": 0,
        "starters_away": 0,
        "absences": {home: [], away: []},
        "source": "indisponible",
        "lineup_status": "unknown",
    }
    ev = _trouver_event_espn(home, away, date_utc=date_utc)
    if not ev:
        return out
    eid = ev.get("id")
    out["event_id"] = eid
    try:
        r = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
            params={"event": eid},
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code != 200:
            return out
        data = r.json()
    except Exception as e:
        log_nba(f"⚠️ ESPN summary {home}/{away} : {e}", level="warning")
        return out

    out["fetch_ok"] = True
    out["source"] = "espn"
    q_w = min(max(NBA_ABSENCE_QUESTIONABLE_WEIGHT, 0.0), 1.0)
    absences = {home: [], away: []}
    for block in data.get("injuries") or []:
        tri = _espn_abbrev_to_nba((block.get("team") or {}).get("abbreviation"))
        if tri not in absences:
            continue
        for it in block.get("injuries") or []:
            status = str(it.get("status") or "").strip().upper()
            nom = (it.get("athlete") or {}).get("displayName") or ""
            if not nom:
                continue
            if status in _ABSENT_STATUSES:
                absences[tri].append((nom, 1.0, status))
            elif status in _QUESTIONABLE_STATUSES and q_w > 0:
                absences[tri].append((nom, q_w, status))
    out["absences"] = absences
    out["injuries_fetched"] = True

    for pblock in (data.get("boxscore") or {}).get("players") or []:
        tri = _espn_abbrev_to_nba((pblock.get("team") or {}).get("abbreviation"))
        n_start = 0
        for stat in pblock.get("statistics") or []:
            for ath in stat.get("athletes") or []:
                if ath.get("starter"):
                    n_start += 1
        if tri == home:
            out["starters_home"] = n_start
        elif tri == away:
            out["starters_away"] = n_start
    if out["starters_home"] >= 5 and out["starters_away"] >= 5:
        out["lineup_status"] = "confirmed"
    return out


def fetch_lineups_injuries_nba(home, away, date_utc=None, rotowire_cache=None):
    """Fusion Rotowire (lineups tôt) + ESPN (injuries / starters late).

    Rotowire ``confirmed``/``expected`` ouvre le gate bien avant le boxscore ESPN
    (souvent vide jusqu'au tip — incompatible avec gel PRE).
    """
    espn = fetch_espn_lineups_injuries_nba(home, away, date_utc=date_utc)
    out = dict(espn)
    out.setdefault("lineup_status", "unknown")
    out["starters_names_home"] = []
    out["starters_names_away"] = []

    rw_all = rotowire_cache if rotowire_cache is not None else fetch_rotowire_lineups_nba()
    rw = (rw_all or {}).get((home, away))
    if not rw:
        return out

    sh, sa = rw.get("starters_home") or [], rw.get("starters_away") or []
    out["starters_names_home"], out["starters_names_away"] = sh, sa
    if len(sh) >= 5:
        out["starters_home"] = max(int(out.get("starters_home") or 0), len(sh))
    if len(sa) >= 5:
        out["starters_away"] = max(int(out.get("starters_away") or 0), len(sa))

    st_h, st_a = rw.get("status_home"), rw.get("status_away")
    if st_h == "confirmed" and st_a == "confirmed":
        out["lineup_status"] = "confirmed"
    elif st_h in ("confirmed", "expected") and st_a in ("confirmed", "expected"):
        if out.get("lineup_status") != "confirmed":
            out["lineup_status"] = "expected" if "expected" in (st_h, st_a) else "confirmed"
    out["source"] = "rotowire+espn" if out.get("fetch_ok") else "rotowire"
    out["fetch_ok"] = True

    # Absences Rotowire (Out) fusionnées si absentes côté ESPN
    absences = out.get("absences") or {home: [], away: []}
    for tri, outs in ((home, rw.get("outs_home") or []), (away, rw.get("outs_away") or [])):
        known = {_norm_player_name(n) for n, *_ in absences.get(tri, [])}
        for nom, inj in outs:
            if "OUT" not in inj.upper() and inj.upper() not in _ABSENT_STATUSES:
                continue
            if _norm_player_name(nom) in known:
                continue
            absences.setdefault(tri, []).append((nom, 1.0, "OUT"))
            known.add(_norm_player_name(nom))
    out["absences"] = absences
    out["injuries_fetched"] = bool(out.get("injuries_fetched") or absences.get(home) is not None)
    return out


def lineups_sont_confirmes_nba(info, tip_utc, maintenant=None):
    """True si on peut parier (gate lineups — **confirmed only** par défaut).

    - OK : Rotowire ``confirmed`` (2 côtés) ou ESPN boxscore 5+5
    - KO : Rotowire ``expected`` (sauf si ``NBA_LINEUP_ACCEPT_EXPECTED=true``)
    - Legacy : ``REQUIRE_STARTERS=false`` → injuries + fenêtre CONFIRM_MINUTES
    """
    if not info or not info.get("fetch_ok"):
        return False
    starters_ok = (
        int(info.get("starters_home") or 0) >= 5
        and int(info.get("starters_away") or 0) >= 5
    )
    status = str(info.get("lineup_status") or "").lower()
    if starters_ok and status == "confirmed":
        return True
    # ESPN 5+5 (ou autre source non-expected) = confirmé de facto
    if starters_ok and status != "expected":
        return True
    maintenant = maintenant or datetime.now(timezone.utc)
    minutes = None
    if tip_utc is not None:
        minutes = (tip_utc - maintenant).total_seconds() / 60.0
    if (
        NBA_LINEUP_ACCEPT_EXPECTED
        and starters_ok
        and status == "expected"
        and minutes is not None
        and 0 < minutes <= NBA_LINEUP_EXPECTED_MINUTES
    ):
        return True
    if NBA_LINEUP_REQUIRE_STARTERS:
        return False
    if not info.get("injuries_fetched") or tip_utc is None or minutes is None:
        return False
    return 0 < minutes <= NBA_LINEUP_CONFIRM_MINUTES


def _charger_player_stats_saison(season_year, season_type="Regular Season", force=False):
    """Charge un snapshot PerGame brut (une saison × un season_type) — cache disque."""
    season_str = _nba_season_str(season_year)
    slug = "preseason" if "pre" in season_type.lower() else "regular"
    chemin = os.path.join(NBA_DATA_DIR, f"player_stats_{season_str}_{slug}_pergame.json")

    if not force and _cache_est_frais(chemin, season_year, ttl_jours=NBA_PLAYER_STATS_CACHE_JOURS):
        cache = _lire_cache_disque(chemin)
        if isinstance(cache, dict) and cache.get("by_name"):
            return cache["by_name"]

    resultat = _nba_api_call(
        leaguedashplayerstats.LeagueDashPlayerStats,
        label=f"leaguedashplayerstats {season_str} {slug}",
        season=season_str,
        season_type_all_star=season_type,
        per_mode_detailed="PerGame",
    )
    by_name = {}
    if resultat is not None:
        try:
            rows = _resultset_vers_dicts(resultat.get_dict())
        except Exception:
            rows = []
        for row in rows:
            nom = row.get("PLAYER_NAME") or ""
            if not nom:
                continue
            by_name[_norm_player_name(nom)] = {
                "name": nom,
                "team": row.get("TEAM_ABBREVIATION"),
                "min": float(row.get("MIN") or 0),
                "pts": float(row.get("PTS") or 0),
                "gp": int(row.get("GP") or 0),
            }
        _ecrire_cache_disque(chemin, {"by_name": by_name, "season": season_year, "type": slug})
    elif os.path.isfile(chemin):
        cache = _lire_cache_disque(chemin) or {}
        by_name = cache.get("by_name") or {}
    return by_name


def _blend_stat(cur, prior, w_cur):
    """Blend linéaire ; si une source manque, prend l'autre."""
    if cur is None and prior is None:
        return 0.0
    if cur is None:
        return float(prior)
    if prior is None:
        return float(cur)
    w = min(max(float(w_cur), 0.0), 1.0)
    return w * float(cur) + (1.0 - w) * float(prior)


def _parse_bref_sps_html(html):
    """Extrait ``{norm_name: {name, pts36}}`` depuis la page BRef SPS.

    Les projections SPS sont en **per 36 minutes** (pas de MPG) — on ne
    garde que ``pts_per_mp`` pour convertir en PPG via les minutes du blend.
    """
    if not html:
        return {}
    # BRef enveloppe souvent le tableau dans des commentaires HTML
    html2 = html.replace("<!--", "").replace("-->", "")
    m = re.search(r'<table[^>]*id="stats"[^>]*>(.*?)</table>', html2, re.I | re.S)
    if not m:
        return {}
    tbody = re.search(r"<tbody>(.*?)</tbody>", m.group(1), re.I | re.S)
    body = tbody.group(1) if tbody else m.group(1)
    by_name = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.I | re.S):
        if 'data-stat="player"' not in row:
            continue
        typ = re.search(r'data-stat="type"[^>]*>([^<]*)', row, re.I)
        if not typ or "projected" not in typ.group(1).strip().lower():
            continue
        pl = re.search(r'data-stat="player"[^>]*>\s*(?:<a[^>]*>)?([^<]+)', row, re.I)
        pts = re.search(r'data-stat="pts_per_mp"[^>]*>([^<]*)', row, re.I)
        if not pl or not pts:
            continue
        nom = pl.group(1).strip()
        try:
            pts36 = float(pts.group(1).strip())
        except ValueError:
            continue
        if not nom or pts36 < 0:
            continue
        by_name[_norm_player_name(nom)] = {"name": nom, "pts36": pts36}
    return by_name


def _charger_bref_sps(season_year, force=False):
    """Charge les projections SPS BRef pour ``season_year`` (année de fin).

    URL : ``projections.cgi?year=YYYY`` (ex. 2027 = saison 2026-27).
    Cache disque ``data/nba/bref_sps_{YYYY}.json`` (TTL ``NBA_PLAYER_SPS_CACHE_JOURS``).
    Échec réseau → ``{}`` (le blend continue sans SPS).
    """
    if not NBA_PLAYER_SPS_ACTIF:
        return {}
    season_year = int(season_year)
    chemin = os.path.join(NBA_DATA_DIR, f"bref_sps_{season_year}.json")
    if not force and _cache_est_frais(chemin, season_year, ttl_jours=NBA_PLAYER_SPS_CACHE_JOURS):
        cache = _lire_cache_disque(chemin)
        if isinstance(cache, dict) and cache.get("by_name") is not None:
            return cache["by_name"]

    url = f"{NBA_BREF_SPS_URL}?year={season_year}"
    by_name = {}
    try:
        r = requests.get(
            url,
            timeout=45,
            headers={"User-Agent": "Mozilla/5.0 (compatible; nba-sniper-sps/1.0)"},
        )
        if r.status_code != 200:
            log_nba(f"⚠️ BRef SPS HTTP {r.status_code} ({url})", level="warning")
        else:
            by_name = _parse_bref_sps_html(r.text)
            if by_name:
                _ecrire_cache_disque(
                    chemin,
                    {"by_name": by_name, "season": season_year, "source": "bref_sps", "n": len(by_name)},
                )
                log_nba(f"📊 BRef SPS {season_year} — {len(by_name)} joueurs projetés (cache {chemin})")
            else:
                log_nba(f"⚠️ BRef SPS {season_year} — parsing vide", level="warning")
    except requests.RequestException as e:
        log_nba(f"⚠️ BRef SPS fetch échoué : {e}", level="warning")

    if not by_name and os.path.isfile(chemin):
        cache = _lire_cache_disque(chemin) or {}
        by_name = cache.get("by_name") or {}
        if by_name:
            log_nba(f"ℹ️ BRef SPS {season_year} — repli cache disque ({len(by_name)} joueurs)", level="warning")
    return by_name


def _projeter_stats_joueur(
    cur, prior, pre, gp_plein, team_change_prior_w, preseason_w,
    sps=None, sps_weight=0.0,
):
    """Construit la projection de rôle (MPG/PPG) pour un joueur.

    - ``cur`` : saison régulière N (peut être vide / 0 GP en début de saison)
    - ``prior`` : saison régulière N-1
    - ``pre`` : présaison N (signal de nouveau rôle post-intersaison)
    - ``sps`` : projection BRef SPS ``{pts36}`` (taux per 36 min) — overlay
      scoring une fois les minutes estimées

    À GP=0 : prior_rôle = blend(présaison, N-1) + overlay SPS sur PPG,
    downweight N-1 si transfert. Puis rampe vers ``cur`` sur ``gp_plein``.
    """
    nom = (cur or prior or pre or sps or {}).get("name") or "?"
    team_cur = (cur or {}).get("team")
    team_prior = (prior or {}).get("team")
    team_pre = (pre or {}).get("team")
    team = team_cur or team_pre or team_prior
    gp_cur = int((cur or {}).get("gp") or 0)
    team_changed = bool(
        team_prior and (team_cur or team_pre)
        and team_prior != (team_cur or team_pre)
    )

    # Prior « rôle attendu cette saison » avant/au début de la régulière
    prior_min = prior_pts = None
    if prior:
        prior_min = float(prior.get("min") or 0)
        prior_pts = float(prior.get("pts") or 0)
        if team_changed:
            # Transfert : N-1 moins fiable (nouveau système / minutes inconnues)
            tcw = min(max(float(team_change_prior_w), 0.0), 1.0)
            prior_min *= tcw
            prior_pts *= tcw

    pre_min = float(pre.get("min") or 0) if pre else None
    pre_pts = float(pre.get("pts") or 0) if pre else None
    pw = min(max(float(preseason_w), 0.0), 1.0) if pre and (pre.get("gp") or 0) > 0 else 0.0

    if prior_min is not None and pre_min is not None and pw > 0:
        role_min = pw * pre_min + (1.0 - pw) * prior_min
        role_pts = pw * pre_pts + (1.0 - pw) * prior_pts
    elif pre_min is not None and pw > 0:
        role_min, role_pts = pre_min, pre_pts
    elif prior_min is not None:
        role_min, role_pts = prior_min, prior_pts
    else:
        role_min = role_pts = None

    # Overlay SPS : PTS/36 → PPG via minutes projetées (SPS n'a pas de MPG)
    sps_used = False
    sps_pts36 = None
    sw = min(max(float(sps_weight), 0.0), 1.0) if sps else 0.0
    if sps and sw > 0 and role_min is not None and role_min > 0:
        try:
            sps_pts36 = float(sps.get("pts36"))
        except (TypeError, ValueError):
            sps_pts36 = None
        if sps_pts36 is not None and sps_pts36 >= 0:
            sps_ppg = (role_min / 36.0) * sps_pts36
            if role_pts is not None:
                role_pts = (1.0 - sw) * float(role_pts) + sw * sps_ppg
            else:
                role_pts = sps_ppg
            sps_used = True

    if gp_plein > 0 and gp_cur > 0 and cur:
        w = min(1.0, gp_cur / float(gp_plein))
        mpg = _blend_stat(cur.get("min"), role_min, w)
        ppg = _blend_stat(cur.get("pts"), role_pts, w)
        source = "blend" if w < 1.0 and role_min is not None else "current"
    elif role_min is not None:
        mpg, ppg, w, source = role_min, role_pts, 0.0, "projection"
    elif cur:
        mpg = float(cur.get("min") or 0)
        ppg = float(cur.get("pts") or 0)
        w, source = 1.0, "current"
    else:
        return None

    return {
        "name": nom,
        "team": team,
        "min": mpg,
        "pts": ppg,
        "gp": gp_cur,
        "gp_prior": int((prior or {}).get("gp") or 0),
        "blend_w": round(w if gp_cur > 0 else 0.0, 3),
        "team_changed": team_changed,
        "source": source,
        "sps_used": sps_used,
        "sps_pts36": sps_pts36,
    }


def fetch_player_stats_nba(season_year=None, force=False):
    """Projection de rôle joueur (PerGame) pour le proxy absences.

    Blend saison régulière N + N-1 + présaison N + prior BRef SPS (PTS/36),
    rampe sur ``NBA_PLAYER_BLEND_GP_PLEIN`` GP — un joueur peu utilisé N-1
    qui démarre N (ou brille en présaison) voit son impact monter rapidement ;
    un transfert downweight le prior N-1 ; SPS régresse le scoring (Marcel).

    Retourne ``{norm_name: {name, team, min, pts, gp, blend_w, source, ...}}``.
    """
    global _player_stats_memo
    season_year = season_year or NBA_SEASON

    if (
        not force
        and _player_stats_memo
        and _player_stats_memo.get("season") == season_year
        and _player_stats_memo.get("mode") == "projection"
    ):
        return _player_stats_memo["by_name"]

    cur = _charger_player_stats_saison(season_year, "Regular Season", force=force)
    prior = _charger_player_stats_saison(season_year - 1, "Regular Season", force=force)
    pre = {}
    if NBA_PLAYER_PRESEASON_ACTIF:
        pre = _charger_player_stats_saison(season_year, "Pre Season", force=force)
    sps = _charger_bref_sps(season_year, force=force) if NBA_PLAYER_SPS_ACTIF else {}

    keys = set(cur) | set(prior) | set(pre)
    # SPS seul ne suffit pas (pas de MPG) — on ne crée pas de joueur SPS-only
    by_name = {}
    for k in keys:
        proj = _projeter_stats_joueur(
            cur.get(k), prior.get(k), pre.get(k),
            NBA_PLAYER_BLEND_GP_PLEIN,
            NBA_PLAYER_TEAM_CHANGE_PRIOR,
            NBA_PLAYER_PRESEASON_WEIGHT,
            sps=sps.get(k),
            sps_weight=NBA_PLAYER_SPS_WEIGHT if NBA_PLAYER_SPS_ACTIF else 0.0,
        )
        if proj:
            by_name[k] = proj

    _player_stats_memo = {"season": season_year, "by_name": by_name, "mode": "projection"}
    return by_name


def _impact_absence_joueur(nom, weight, player_stats):
    """Impact points estimé d'un absent : (MPG/48) × surplus PPG × scale × weight.

    MPG/PPG viennent de la **projection blendée** (N / N-1 / présaison / SPS),
    pas uniquement de la saison passée.
    """
    stats = (player_stats or {}).get(_norm_player_name(nom))
    if not stats:
        return 0.0, None
    mpg = float(stats.get("min") or 0)
    if mpg < NBA_STAR_MIN_MPG:
        return 0.0, stats
    surplus = max(0.0, float(stats.get("pts") or 0) - NBA_STAR_REPLACEMENT_PPG)
    impact = (mpg / 48.0) * surplus * NBA_STAR_IMPACT_SCALE * float(weight)
    return impact, stats


def calculer_impact_absences_nba(home, away, absences_by_team, player_stats=None):
    """Retourne (delta_mu_home, delta_mu_away, detail_str).

    Un joueur Out côté domicile diminue ``mu_home`` (perte offensive) et
    augmente légèrement ``mu_away`` (défense affaiblie / espace adverse).
    Impacts basés sur la projection de rôle blendée (voir ``fetch_player_stats_nba``).
    """
    if not NBA_ABSENCES_ACTIF:
        return 0.0, 0.0, ""
    player_stats = player_stats if player_stats is not None else fetch_player_stats_nba()
    d_home = d_away = 0.0
    details = []
    for tri, side in ((home, "home"), (away, "away")):
        for nom, weight, status in (absences_by_team or {}).get(tri) or []:
            impact, _st = _impact_absence_joueur(nom, weight, player_stats)
            if impact <= 0.05:
                continue
            if side == "home":
                d_home -= impact
                d_away += impact * NBA_ABSENCE_OPP_SHARE
            else:
                d_away -= impact
                d_home += impact * NBA_ABSENCE_OPP_SHARE
            details.append(f"{tri}:{nom}({status[:3]},{impact:.1f})")
    return round(d_home, 2), round(d_away, 2), ";".join(details[:8])


def appliquer_simulations_nba(probas, lignes_spread=None, lignes_total=None):
    """Remplace les probas spread/total par le Monte Carlo discret, si actif.

    Le moneyline de lecture suit aussi la simulation (prolongation incluse).
    Sans numpy, ou si NBA_SIM_ACTIF=false, les probas normales restent en place.
    """
    if not NBA_SIM_ACTIF or not numpy_disponible() or not probas:
        return probas
    try:
        sim = simuler_match_nba(
            float(probas["mu_home"]),
            float(probas["mu_away"]),
            float(probas.get("sigma_home") or 12.0),
            float(probas.get("sigma_away") or 12.0),
            float(probas.get("rho") or 0.0),
            n=NBA_SIM_N,
            seed_key=(
                f"{probas.get('home')}|{probas.get('away')}|{probas.get('date')}|"
                f"{float(probas['mu_home']):.2f}|{float(probas['mu_away']):.2f}|"
                f"{float(probas.get('sigma_home') or 0):.3f}|{NBA_SIM_N}"
            ),
            lignes_spread=list(lignes_spread if lignes_spread is not None else (probas.get("spread") or {})),
            lignes_total=list(lignes_total if lignes_total is not None else (probas.get("total") or {})),
        )
    except (RuntimeError, ValueError, TypeError) as e:
        log_nba(f"⚠️ Simulations NBA indisponibles, repli formule : {e}", level="warning")
        return probas
    out = dict(probas)
    out["moneyline"] = {"domicile": sim["p_home"], "exterieur": sim["p_away"]}
    if sim.get("spread"):
        merged = dict(out.get("spread") or {})
        merged.update(sim["spread"])
        out["spread"] = merged
    if sim.get("total"):
        merged_t = dict(out.get("total") or {})
        merged_t.update(sim["total"])
        out["total"] = merged_t
    out["simulation"] = sim
    out["sim_n"] = sim["n"]
    out["sim_se"] = sim["se_home"]
    return out


def _recompute_probas_mu_nba(probas, mu_h, mu_a, sigma_h, sigma_a, rho, lignes_spread=None, lignes_total=None):
    """Recalcule ML / spread / total à partir de mu + sigma."""
    p_dom, p_ext = prob_moneyline_nba(mu_h, mu_a, sigma_h, sigma_a, rho)
    out = dict(probas)
    out["mu_home"] = round(mu_h, 2)
    out["mu_away"] = round(mu_a, 2)
    out["sigma_home"] = sigma_h
    out["sigma_away"] = sigma_a
    out["rho"] = rho
    out["moneyline"] = {"domicile": round(p_dom, 4), "exterieur": round(p_ext, 4)}
    spreads = {}
    for ligne in (lignes_spread if lignes_spread is not None else (probas.get("spread") or {}).keys()):
        p_d, p_p, p_e = prob_spread_nba(mu_h, mu_a, ligne, sigma_h, sigma_a, rho)
        spreads[ligne] = {"domicile": round(p_d, 4), "push": round(p_p, 4), "exterieur": round(p_e, 4)}
    totals = {}
    for ligne in (lignes_total if lignes_total is not None else (probas.get("total") or {}).keys()):
        p_o, p_p, p_u = prob_total_nba(mu_h, mu_a, ligne, sigma_h, sigma_a, rho)
        totals[ligne] = {"over": round(p_o, 4), "push": round(p_p, 4), "under": round(p_u, 4)}
    out["spread"] = spreads
    out["total"] = totals
    return appliquer_simulations_nba(out, lignes_spread=list(spreads), lignes_total=list(totals))


def elargir_sigma_incertitude_nba(probas, gp_moyen=None, abs_pts=0.0, lignes_spread=None, lignes_total=None):
    """Élargit sigma si GP faible ou absences lourdes, puis recalcule les probas."""
    if not NBA_SIGMA_UNCERTAINTY_ACTIF:
        return probas
    gp_plein = max(NBA_MODEL_TRUST_GP_PLEIN, 1.0)
    gp = max(float(gp_moyen or 0.0), 0.0)
    facteur = 1.0 + NBA_SIGMA_GP_EXTRA * max(0.0, 1.0 - min(gp, gp_plein) / gp_plein)
    facteur += NBA_SIGMA_ABS_PER_PT * max(float(abs_pts or 0.0), 0.0)
    if abs(facteur - 1.0) < 1e-9:
        return probas
    sigma_h = float(probas.get("sigma_home") or nba_params.get_sigma_team()) * facteur
    sigma_a = float(probas.get("sigma_away") or nba_params.get_sigma_team()) * facteur
    return _recompute_probas_mu_nba(
        probas, float(probas["mu_home"]), float(probas["mu_away"]),
        sigma_h, sigma_a, probas.get("rho"),
        lignes_spread=lignes_spread, lignes_total=lignes_total,
    )


def ajuster_probas_apres_absences_nba(probas, delta_mu_home, delta_mu_away, lignes_spread=None, lignes_total=None):
    """Recalcule moneyline/spread/total après déplacement des mu (absences)."""
    if abs(delta_mu_home) < 1e-9 and abs(delta_mu_away) < 1e-9:
        out = dict(probas)
        out["delta_mu_home_absences"] = 0.0
        out["delta_mu_away_absences"] = 0.0
        out["delta_total_absences"] = 0.0
        return out
    mu_h = max(float(probas["mu_home"]) + float(delta_mu_home), 1.0)
    mu_a = max(float(probas["mu_away"]) + float(delta_mu_away), 1.0)
    abs_pts = abs(float(delta_mu_home)) + abs(float(delta_mu_away))
    gp_moyen = (
        float((probas.get("rating_home") or {}).get("gp") or 0)
        + float((probas.get("rating_away") or {}).get("gp") or 0)
    ) / 2.0
    out = _recompute_probas_mu_nba(
        probas, mu_h, mu_a,
        probas.get("sigma_home"), probas.get("sigma_away"), probas.get("rho"),
        lignes_spread=lignes_spread, lignes_total=lignes_total,
    )
    out["delta_mu_home_absences"] = delta_mu_home
    out["delta_mu_away_absences"] = delta_mu_away
    out["delta_total_absences"] = round(
        (mu_h + mu_a) - (float(probas["mu_home"]) + float(probas["mu_away"])), 2
    )
    out = elargir_sigma_incertitude_nba(
        out, gp_moyen=gp_moyen, abs_pts=abs_pts,
        lignes_spread=lignes_spread, lignes_total=lignes_total,
    )
    return out


def _logit_nba(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid_nba(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _charger_platt_nba():
    global _platt_cache_nba
    if _platt_cache_nba is not None:
        return _platt_cache_nba
    path = NBA_CALIB_PLATT_FILE
    if not os.path.isabs(path):
        path = os.path.join(_PROJECT_ROOT, path)
    if not os.path.isfile(path):
        _platt_cache_nba = {}
        return _platt_cache_nba
    try:
        with open(path, encoding="utf-8") as f:
            _platt_cache_nba = json.load(f) or {}
    except (OSError, json.JSONDecodeError):
        _platt_cache_nba = {}
    return _platt_cache_nba


def _appliquer_platt_p_nba(p, marche):
    if not NBA_CALIB_PLATT_ACTIF or p is None:
        return p
    params = (_charger_platt_nba().get(str(marche).upper()) or {})
    if "a" not in params or "b" not in params:
        return p
    b = float(params["b"])
    # Garde-fou : une pente ~0 ou négative détruit le ranking (fit sur ligne non principale).
    if b < 0.25 or b > 2.5:
        return p
    return _sigmoid_nba(float(params["a"]) + b * _logit_nba(p))


def calibrer_probabilites_platt_nba(probas):
    """Calibration Platt par marché (identité si fichier absent)."""
    if not NBA_CALIB_PLATT_ACTIF or not probas:
        return probas
    out = copy.deepcopy(probas)
    ml = out.get("moneyline") or {}
    if "domicile" in ml and "exterieur" in ml:
        p_d = _appliquer_platt_p_nba(ml["domicile"], "ML")
        p_e = 1.0 - p_d
        s = p_d + p_e
        out["moneyline"] = {"domicile": round(p_d / s, 4), "exterieur": round(p_e / s, 4)}
    spreads = {}
    for ligne, probs in (out.get("spread") or {}).items():
        p_d = _appliquer_platt_p_nba(probs.get("domicile"), "SPREAD")
        p_e = _appliquer_platt_p_nba(probs.get("exterieur"), "SPREAD")
        p_p = float(probs.get("push") or 0.0)
        scale = max(1.0 - p_p, 1e-6)
        s = (p_d or 0) + (p_e or 0)
        if s <= 0:
            spreads[ligne] = probs
            continue
        spreads[ligne] = {
            "domicile": round((p_d / s) * scale, 4),
            "push": round(p_p, 4),
            "exterieur": round((p_e / s) * scale, 4),
        }
    out["spread"] = spreads
    totals = {}
    for ligne, probs in (out.get("total") or {}).items():
        p_o = _appliquer_platt_p_nba(probs.get("over"), "TOTAL")
        p_u = _appliquer_platt_p_nba(probs.get("under"), "TOTAL")
        p_p = float(probs.get("push") or 0.0)
        scale = max(1.0 - p_p, 1e-6)
        s = (p_o or 0) + (p_u or 0)
        if s <= 0:
            totals[ligne] = probs
            continue
        totals[ligne] = {
            "over": round((p_o / s) * scale, 4),
            "push": round(p_p, 4),
            "under": round((p_u / s) * scale, 4),
        }
    out["total"] = totals
    return out


def _facteur_scoring_recent_nba(par_equipe, date_ref, league_avg):
    """Ratio total ligue récent / total implicite du snapshot PIT (clip 0.92-1.08)."""
    if NBA_SCORING_RECENT_JOURS <= 0:
        return 1.0
    d_ref = _parse_date_nba(date_ref)
    if not d_ref:
        return 1.0
    d0 = d_ref - timedelta(days=NBA_SCORING_RECENT_JOURS)
    seen, totaux = set(), []
    date_cut = d_ref.isoformat()
    d0_s = d0.isoformat()
    for games in (par_equipe or {}).values():
        for g in games:
            d = str(g.get("date") or "")[:10]
            if not (d0_s <= d < date_cut):
                continue
            gid = g.get("game_id")
            if gid in seen:
                continue
            seen.add(gid)
            try:
                totaux.append(float(g.get("pts") or 0) + float(g.get("pts_adv") or 0))
            except (TypeError, ValueError):
                continue
    if len(totaux) < 20:
        return 1.0
    recent = sum(totaux) / len(totaux)
    lg_rtg = float((league_avg or {}).get("off_rating") or 114.0)
    lg_pace = float((league_avg or {}).get("pace") or 99.0)
    model_lg = 2.0 * lg_rtg * lg_pace / 100.0
    if model_lg <= 1.0:
        return 1.0
    return min(max(recent / model_lg, 0.92), 1.08)


# ==========================================
# 6. MOTEUR MATHÉMATIQUE — ratings ajustés, distribution, probabilités marché
# ==========================================
#
# Pipeline (walk-forward strict, aucune donnée >= date_ref utilisée) :
#
#   records par équipe (get_dict per-game)
#       -> stats brutes decay-pondérées (demi-vie NBA_RATING_HALF_LIFE_JOURS)
#       -> moyenne ligue du jour (cross-section des équipes déjà actives)
#       -> AdjORtg/AdjDRtg itératifs (SoS KenPom additif, PIT-safe, cache)
#       -> Four Factors decay (eFG/TOV/ORB/FTA + opp_*) + matchup Off×Def
#       -> shrinkage bayésien vers la moyenne ligue (n_prior)
#       -> blend saison N / saison N-1 (prior N-1 aussi SoS-ajusté)
#       -> mu_home / mu_away (blend Adj-cross × FF-matchup × Pace)
#       -> ajustements HCA / repos-B2B / altitude
#       -> distribution bivariée Normale (sigma_home, sigma_away, rho)
#       -> probabilités moneyline / spread (avec push) / total (avec push)
#
# Analogue au moteur foot (Dixon-Coles + shrink + blend N-1) et NHL (xG +
# shrink PP/PK + blend N-1 + fatigue calendrier), mais distribution Normale
# bivariée sur la marge/total plutôt qu'une matrice de score Poisson —
# justifié par le volume de points NBA (~110-120/équipe, quasi-gaussien par
# TCL) contre le faible effectif de buts foot/NHL. Voir le plan
# `sniper_nba_value_bets` (section "Pourquoi pas le pattern Poisson/DC").


def _parse_date_nba(date_str):
    """Parse une date 'YYYY-MM-DD' (ou 'YYYY-MM-DD HH:MM...') → date, ou None."""
    if not date_str:
        return None
    try:
        return datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _decay_poids(age_jours, half_life_jours):
    """Poids exponentiel selon l'ancienneté (jours) : 0.5^(age/demi_vie).
    `half_life_jours <= 0` désactive la décroissance (poids uniforme = 1.0)."""
    if half_life_jours is None or half_life_jours <= 0:
        return 1.0
    return 0.5 ** (max(age_jours, 0) / half_life_jours)


def _grouper_records_par_equipe(records):
    """Regroupe les enregistrements fusionnés (`_fusionner_logs_saison`) par
    équipe, triés chronologiquement (date, game_id)."""
    par_equipe = {}
    for r in records:
        if r.get("poss") is None or r.get("off_rating") is None:
            continue
        par_equipe.setdefault(r["team"], []).append(r)
    for team in par_equipe:
        par_equipe[team].sort(key=lambda g: (g["date"], g["game_id"]))
    return par_equipe


_FF_KEYS = (
    "efg_pct", "tov_pct", "oreb_pct", "fta_rate",
    "opp_efg_pct", "opp_tov_pct", "opp_oreb_pct", "opp_fta_rate",
)


def _stats_brutes_decay_equipe(games_avant, date_ref, half_life_jours):
    """Stats brutes (OFF/DEF rating pondérés possessions, Pace, Four Factors)
    d'une équipe à partir de ses matchs de la saison en cours strictement
    AVANT `date_ref`, pondérés par décroissance temporelle exponentielle.

    Retourne ``None`` si l'équipe n'a encore aucun match cette saison.
    `effective_gp` (somme des poids de décroissance, unité "matchs") sert de
    taille d'échantillon au shrinkage bayésien ; `gp` (compte brut, non
    pondéré) sert de rampe au blend saison N-1.
    """
    if not games_avant:
        return None
    ref = _parse_date_nba(date_ref)
    poids_poss_total = 0.0
    effective_gp = 0.0
    off_num = 0.0
    def_num = 0.0
    pace_num = 0.0
    ff_num = {k: 0.0 for k in _FF_KEYS}
    for g in games_avant:
        d = _parse_date_nba(g.get("date"))
        age_jours = (ref - d).days if (ref and d) else 0
        w = _decay_poids(age_jours, half_life_jours)
        poss = float(g.get("poss") or 0)
        off_num += w * poss * float(g.get("off_rating") or 0)
        def_num += w * poss * float(g.get("def_rating") or 0)
        poids_poss_total += w * poss
        pace_num += w * float(g.get("pace") or 0)
        effective_gp += w
        for k in _FF_KEYS:
            val = g.get(k)
            if val is not None:
                ff_num[k] += w * poss * float(val)
    if poids_poss_total <= 0 or effective_gp <= 0:
        return None
    out = {
        "off_rating": off_num / poids_poss_total,
        "def_rating": def_num / poids_poss_total,
        "pace": pace_num / effective_gp,
        "effective_gp": effective_gp,
        "gp": len(games_avant),
    }
    for k in _FF_KEYS:
        out[k] = ff_num[k] / poids_poss_total
    return out


def _snapshot_ligue_decay(par_equipe, date_ref, half_life_jours):
    """Stats brutes decay-pondérées de chaque équipe à `date_ref` (walk-forward
    strict : ne regarde que les matchs de `par_equipe` avec `date < date_ref`).
    Retourne un dict team -> stats (ou ``None`` si l'équipe n'a aucun match)."""
    snap = {}
    for team, games in par_equipe.items():
        games_avant = [g for g in games if str(g.get("date") or "")[:10] < str(date_ref)[:10]]
        snap[team] = _stats_brutes_decay_equipe(games_avant, date_ref, half_life_jours)
    return snap


def _moyennes_ligue_depuis_snapshot(snap):
    """Moyenne ligue (ORtg/DRtg/Pace + Four Factors) = moyenne cross-section
    des stats brutes des équipes déjà actives à `date_ref` — reste
    point-in-time. Retourne ``None`` si aucune équipe n'a encore joué."""
    actifs = [s for s in snap.values() if s]
    if not actifs:
        return None
    out = {
        "off_rating": sum(s["off_rating"] for s in actifs) / len(actifs),
        "def_rating": sum(s["def_rating"] for s in actifs) / len(actifs),
        "pace": sum(s["pace"] for s in actifs) / len(actifs),
    }
    for k in _FF_KEYS:
        vals = [s[k] for s in actifs if s.get(k) is not None]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out


# Cache mémoire SoS : beaucoup de matchs partagent la même date_ref (soirée NBA)
# et --tune réévalue des centaines de fois le même snapshot → gain majeur.
_sos_snap_cache: dict = {}
_sos_fin_saison_cache: dict = {}


def _neutraliser_hca_game(ortg, drtg, domicile, hca_pts):
    """Retire l'avantage domicile des ratings de match avant le SoS.

    Sans cela, les équipes à calendrier domicile-lourd gonflent leur AdjO
    (et sous-estiment leur AdjD). HCA est réappliqué à la prédiction via
    `calculer_mu_points` — il ne doit pas aussi polluer les ratings de base.
    """
    if hca_pts <= 0:
        return float(ortg), float(drtg)
    if domicile:
        return float(ortg) - hca_pts, float(drtg) + hca_pts
    return float(ortg) + hca_pts, float(drtg) - hca_pts


def _snapshot_ligue_sos(par_equipe, date_ref, half_life_jours, league_avg, n_iter=None):
    """AdjORtg / AdjDRtg itératifs (KenPom additif) à `date_ref`, walk-forward.

    Pour chaque match strictement avant `date_ref` ::

        adj_o_contrib = ortg_neutre - (opp_adj_d - lg_d)
        adj_d_contrib = drtg_neutre - (opp_adj_o - lg_o)

    (défense mauvaise / ORtg élevé adverse → on dégonfle / crédite).
    Itération Jacobi jusqu'à ``n_iter`` (défaut ``NBA_SOS_ITERS``). Pace /
    effective_gp / gp restent ceux du snapshot brut (SoS ne touche que Off/Def).

    Retourne un dict team → stats (même forme que `_snapshot_ligue_decay`),
    ou le snapshot brut si SoS désactivé / trop peu de matchs.
    """
    if not nba_params.get_sos_actif():
        return _snapshot_ligue_decay(par_equipe, date_ref, half_life_jours)

    n_iter = int(n_iter if n_iter is not None else nba_params.get_sos_iters())
    lg_o = float(league_avg["off_rating"])
    lg_d = float(league_avg["def_rating"])
    hca_pts = lg_o * float(nba_params.get_hca())

    cache_key = (
        id(par_equipe), date_ref, float(half_life_jours or 0), n_iter,
        round(lg_o, 4), round(lg_d, 4), round(hca_pts, 4),
    )
    if cache_key in _sos_snap_cache:
        return _sos_snap_cache[cache_key]

    snap_brut = _snapshot_ligue_decay(par_equipe, date_ref, half_life_jours)
    ref = _parse_date_nba(date_ref)

    # Contributions par équipe : liste de (w_poss, ortg_n, drtg_n, opp, w_match)
    contribs: dict[str, list] = {}
    for team, games in par_equipe.items():
        rows = []
        for g in games:
            if g["date"] >= date_ref:
                continue
            opp = g.get("opponent")
            if not opp:
                continue
            d = _parse_date_nba(g.get("date"))
            age_jours = (ref - d).days if (ref and d) else 0
            w = _decay_poids(age_jours, half_life_jours)
            poss = float(g.get("poss") or 0)
            if poss <= 0 or w <= 0:
                continue
            ortg_n, drtg_n = _neutraliser_hca_game(
                g.get("off_rating") or lg_o,
                g.get("def_rating") or lg_d,
                bool(g.get("domicile")),
                hca_pts,
            )
            rows.append((w * poss, ortg_n, drtg_n, opp, w))
        if rows:
            contribs[team] = rows

    if len(contribs) < 2:
        _sos_snap_cache[cache_key] = snap_brut
        return snap_brut

    # Init : ratings bruts decay (ou moyenne ligue)
    adj_o = {}
    adj_d = {}
    for team, brut in snap_brut.items():
        if brut:
            adj_o[team] = float(brut["off_rating"])
            adj_d[team] = float(brut["def_rating"])
        else:
            adj_o[team] = lg_o
            adj_d[team] = lg_d
    # Équipes présentes dans contribs mais absentes du snap (ne devrait pas arriver)
    for team in contribs:
        adj_o.setdefault(team, lg_o)
        adj_d.setdefault(team, lg_d)

    for _ in range(max(n_iter, 1)):
        new_o = dict(adj_o)
        new_d = dict(adj_d)
        for team, rows in contribs.items():
            o_num = d_num = w_tot = 0.0
            for w_poss, ortg_n, drtg_n, opp, _w in rows:
                opp_d = adj_d.get(opp, lg_d)
                opp_o = adj_o.get(opp, lg_o)
                o_num += w_poss * (ortg_n - (opp_d - lg_d))
                d_num += w_poss * (drtg_n - (opp_o - lg_o))
                w_tot += w_poss
            if w_tot > 0:
                new_o[team] = o_num / w_tot
                new_d[team] = d_num / w_tot
        adj_o, adj_d = new_o, new_d

    snap_adj = {}
    for team, brut in snap_brut.items():
        if not brut:
            snap_adj[team] = None
            continue
        row = {
            "off_rating": adj_o.get(team, brut["off_rating"]),
            "def_rating": adj_d.get(team, brut["def_rating"]),
            "pace": brut["pace"],
            "effective_gp": brut["effective_gp"],
            "gp": brut["gp"],
        }
        # Four Factors : pas de SoS itératif dédié ici (le matchup Off×Def
        # adversaire joue ce rôle à la prédiction) — on propage les moyennes
        # decay du snapshot brut.
        for k in _FF_KEYS:
            if k in brut:
                row[k] = brut[k]
        snap_adj[team] = row

    _sos_snap_cache[cache_key] = snap_adj
    return snap_adj


def stats_fin_saison_sos_nba(season_year, force=False):
    """Cumul fin de saison **opponent-adjusted** (même SoS que le live).

    Sert de prior N-1 cohérent avec les ratings Adj de la saison en cours
    (évite de blender Adj courant avec ORtg brut N-1). Cache mémoire par
    saison ; `force=True` invalide.
    """
    global _sos_fin_saison_cache
    if force:
        _sos_fin_saison_cache.pop(season_year, None)
    if season_year in _sos_fin_saison_cache:
        return _sos_fin_saison_cache[season_year]

    records = _fusionner_logs_saison(season_year, force=force)
    if not records:
        _sos_fin_saison_cache[season_year] = {}
        return {}

    par_equipe = _grouper_records_par_equipe(records)
    # date_ref après le dernier match → tous les matchs de la saison inclus
    dates = [g["date"] for games in par_equipe.values() for g in games]
    if not dates:
        _sos_fin_saison_cache[season_year] = {}
        return {}
    last = max(dates)
    # J+1 pour inclure last (filtre strict `< date_ref`)
    try:
        last_d = datetime.strptime(last, "%Y-%m-%d").date()
        date_ref = (last_d + timedelta(days=1)).isoformat()
    except ValueError:
        date_ref = "9999-12-31"

    # Fin de saison : pas de décroissance (poids uniforme) pour un prior stable
    snap_brut = _snapshot_ligue_decay(par_equipe, date_ref, half_life_jours=0)
    league_avg = _moyennes_ligue_depuis_snapshot(snap_brut) or nba_params.get_league_avg_fallback()
    snap_adj = _snapshot_ligue_sos(par_equipe, date_ref, half_life_jours=0, league_avg=league_avg)

    finaux = {}
    for team, s in snap_adj.items():
        if not s:
            continue
        row = {
            "games_played": int(s["gp"]),
            "off_rating": float(s["off_rating"]),
            "def_rating": float(s["def_rating"]),
            "pace": float(s["pace"]),
        }
        for k in _FF_KEYS:
            if k in s:
                row[k] = float(s[k])
        finaux[team] = row
    _sos_fin_saison_cache[season_year] = finaux
    return finaux


def _ff_defaults_from_league(league_avg):
    """Four Factors ligue (ou fallback params) pour shrinkage / matchup."""
    fb = nba_params.get_ff_league_fallback()
    out = {}
    for k in _FF_KEYS:
        if league_avg and league_avg.get(k) is not None:
            out[k] = float(league_avg[k])
        else:
            out[k] = float(fb[k])
    return out


def _rating_ajuste_equipe(team, snap, league_avg, prior_n1, n_prior, blend_gp_plein):
    """Rating ajusté d'une équipe : shrinkage bayésien vers `league_avg`
    (poids `n_prior`, taille d'échantillon = `effective_gp` decay-pondéré)
    puis blend avec le rating de fin de saison précédente `prior_n1` (rampe
    sur GP comptés jusqu'à `blend_gp_plein`, pattern `NHL_BLEND_GP_PLEIN`).

    `snap` est attendu **déjà SoS-ajusté** (AdjORtg/AdjDRtg) quand
    `NBA_SOS_ACTIF` ; `prior_n1` idem via `stats_fin_saison_sos_nba`.
    Propage aussi les Four Factors (shrink + blend N-1).

    Sans aucun match cette saison : pur prior N-1 si disponible, sinon
    moyenne ligue (équipe d'expansion / prior manquant)."""
    brut = snap.get(team)
    prior = (prior_n1 or {}).get(team)
    prior_valide = bool(prior) and prior.get("games_played", 0) > 0 and prior.get("off_rating") is not None
    lg_ff = _ff_defaults_from_league(league_avg)

    def _pack(off, deff, pace, gp, ff_src, ff_prior=None, w_cur=1.0):
        out = {"off_rating": off, "def_rating": deff, "pace": pace, "gp": gp}
        for k in _FF_KEYS:
            cur = ff_src.get(k, lg_ff[k]) if ff_src else lg_ff[k]
            if ff_prior is not None and k in ff_prior and w_cur < 1.0:
                out[k] = w_cur * cur + (1.0 - w_cur) * float(ff_prior[k])
            else:
                out[k] = cur
        return out

    if not brut:
        if prior_valide:
            return _pack(
                prior["off_rating"], prior["def_rating"], prior["pace"], 0,
                {k: prior[k] for k in _FF_KEYS if k in prior} or lg_ff,
            )
        return _pack(
            league_avg["off_rating"], league_avg["def_rating"], league_avg["pace"], 0, lg_ff,
        )

    eff_gp = brut["effective_gp"]
    shrink_off = (eff_gp * brut["off_rating"] + n_prior * league_avg["off_rating"]) / (eff_gp + n_prior)
    shrink_def = (eff_gp * brut["def_rating"] + n_prior * league_avg["def_rating"]) / (eff_gp + n_prior)
    shrink_pace = (eff_gp * brut["pace"] + n_prior * league_avg["pace"]) / (eff_gp + n_prior)
    shrink_ff = {}
    for k in _FF_KEYS:
        raw = brut.get(k, lg_ff[k])
        shrink_ff[k] = (eff_gp * float(raw) + n_prior * lg_ff[k]) / (eff_gp + n_prior)

    gp = brut["gp"]
    if prior_valide and blend_gp_plein > 0:
        w = min(1.0, gp / blend_gp_plein)
        return _pack(
            w * shrink_off + (1.0 - w) * prior["off_rating"],
            w * shrink_def + (1.0 - w) * prior["def_rating"],
            w * shrink_pace + (1.0 - w) * prior["pace"],
            gp,
            shrink_ff,
            ff_prior=prior,
            w_cur=w,
        )
    return _pack(shrink_off, shrink_def, shrink_pace, gp, shrink_ff)


def _contexte_repos_equipe(games_avant, date_ref):
    """(is_b2b, rest_jours) d'une équipe à `date_ref`, à partir de son dernier
    match connu strictement avant. `is_b2b` = match la veille (0 ou 1 jour de
    repos). Retourne ``(False, None)`` si aucun match antérieur (1er match
    de la saison pour cette équipe)."""
    if not games_avant:
        return False, None
    dernier = games_avant[-1]
    d_ref = _parse_date_nba(date_ref)
    d_last = _parse_date_nba(dernier.get("date"))
    if not d_ref or not d_last:
        return False, None
    diff = (d_ref - d_last).days
    return diff <= 1, diff


def _contexte_repos_schedule_nba(team, date_ref, season_year=None):
    """Repos lu sur le calendrier UTC, sans dépendre des box scores.

    Utile quand stats.nba.com timeout et que le cache game logs est absent
    ou en retard : le schedule suffit pour savoir si l'équipe a joué la veille.
    Retourne ``None`` si le calendrier n'a aucun match antérieur.
    """
    if not team or not date_ref:
        return None
    d_ref = _parse_date_nba(str(date_ref)[:10])
    if not d_ref:
        return None
    season_year = season_year or NBA_SEASON
    dates = []
    for saison in (season_year, season_year - 1):
        for m in _lire_schedule_disque_nba(saison) or []:
            if team not in (m.get("domicile"), m.get("exterieur")):
                continue
            d = str(m.get("date_utc") or "")[:10]
            if d and d < str(date_ref)[:10]:
                dates.append(d)
    if not dates:
        return None
    d_last = _parse_date_nba(max(dates))
    if not d_last:
        return None
    diff = (d_ref - d_last).days
    return diff <= 1, diff


def _ff_to_ortg(efg, tov, orb, fta, coefs=None):
    """Convertit un quadruplet Four Factors (fractions 0-1) → ORtg (pts/100).

    OLS calibré sur ~12k box scores 2021-26 (R²≈0.95) ; mêmes coefs pour
    reconstruire un DRtg à partir des opp_* adverses.
    """
    c = coefs or nba_params.get_ff_coefs()
    return (
        float(c["intercept"])
        + float(c["efg"]) * float(efg)
        + float(c["tov"]) * float(tov)
        + float(c["orb"]) * float(orb)
        + float(c["fta"]) * float(fta)
    )


def _cross_ff(team_val, opp_val, lg_val):
    """Cross multiplicatif style Off×Def, borné pour éviter explosions."""
    lg = max(float(lg_val), 1e-6)
    return (float(team_val) / lg) * (float(opp_val) / lg) * lg


def _matchup_ortg_four_factors(rating_off, rating_def, league_avg):
    """ORtg attendu de l'attaque `rating_off` face à la défense `rating_def`.

    Croise chaque facteur offensif avec le facteur défensif adverse
    (``opp_*`` = ce que la défense laisse / force), puis convertit via OLS.
    """
    lg = _ff_defaults_from_league(league_avg)
    efg = _cross_ff(rating_off.get("efg_pct", lg["efg_pct"]), rating_def.get("opp_efg_pct", lg["opp_efg_pct"]), lg["efg_pct"])
    # TOV : défense qui force beaucoup de pertes (opp_tov élevé) → tov matchup ↑
    tov = _cross_ff(rating_off.get("tov_pct", lg["tov_pct"]), rating_def.get("opp_tov_pct", lg["opp_tov_pct"]), lg["tov_pct"])
    orb = _cross_ff(rating_off.get("oreb_pct", lg["oreb_pct"]), rating_def.get("opp_oreb_pct", lg["opp_oreb_pct"]), lg["oreb_pct"])
    fta = _cross_ff(rating_off.get("fta_rate", lg["fta_rate"]), rating_def.get("opp_fta_rate", lg["opp_fta_rate"]), lg["fta_rate"])
    # Bornes physiques raisonnables (fractions)
    efg = min(max(efg, 0.30), 0.75)
    tov = min(max(tov, 0.05), 0.25)
    orb = min(max(orb, 0.05), 0.50)
    fta = min(max(fta, 0.05), 0.55)
    return _ff_to_ortg(efg, tov, orb, fta)


def calculer_mu_points(
    rating_home,
    rating_away,
    league_avg,
    hca=None,
    home_b2b=False,
    away_b2b=False,
    home_rest_jours=None,
    away_rest_jours=None,
    altitude_domicile=False,
):
    """Points attendus (mu_home, mu_away) — blend de :

    1. Cross-multiplicatif AdjORtg × AdjDRtg × Pace/lg (chemin historique)
    2. Four Factors matchup → ORtg OLS × Pace (si ``NBA_FF_ACTIF``)

    Ajustements home court / repos-B2B / altitude appliqués aux ratings
    avant les deux chemins. Poids FF = ``NBA_FF_BLEND``.
    """
    hca = nba_params.get_hca() if hca is None else hca
    b2b_atk_pct = nba_params.get_b2b_atk_pct()
    b2b_def_pct = nba_params.get_b2b_def_pct()
    rest_bonus_pct = nba_params.get_rest_bonus_pct()
    altitude_bonus = nba_params.get_altitude_bonus()

    home_off = rating_home["off_rating"] * (1.0 + hca)
    home_def = rating_home["def_rating"] * (1.0 - hca)
    away_off = rating_away["off_rating"]
    away_def = rating_away["def_rating"]

    if altitude_domicile:
        home_off *= 1.0 + altitude_bonus
        away_off *= 1.0 - altitude_bonus * 0.5

    if home_b2b:
        home_off *= 1.0 - b2b_atk_pct
        home_def *= 1.0 + b2b_def_pct
    elif home_rest_jours is not None and home_rest_jours >= 2:
        home_off *= 1.0 + rest_bonus_pct

    if away_b2b:
        away_off *= 1.0 - b2b_atk_pct
        away_def *= 1.0 + b2b_def_pct
    elif away_rest_jours is not None and away_rest_jours >= 2:
        away_off *= 1.0 + rest_bonus_pct

    lg_rtg = max(league_avg["off_rating"], 1.0)
    pace_match = (rating_home["pace"] + rating_away["pace"]) / 2.0 / 100.0

    mu_home_adj = (home_off / lg_rtg) * (away_def / lg_rtg) * lg_rtg * pace_match
    mu_away_adj = (away_off / lg_rtg) * (home_def / lg_rtg) * lg_rtg * pace_match

    if not nba_params.get_ff_actif():
        return max(mu_home_adj, 1.0), max(mu_away_adj, 1.0)

    # Ratings "ajustés contexte" pour le matchup FF : on réutilise les
    # Four Factors du rating de base (HCA/B2B agissent via le blend final
    # en déplaçant mu_adj ; les FF bruts restent des skill estimates).
    ortg_home_ff = _matchup_ortg_four_factors(rating_home, rating_away, league_avg)
    ortg_away_ff = _matchup_ortg_four_factors(rating_away, rating_home, league_avg)
    # Appliquer HCA/B2B/altitude en échelle relative sur l'ORtg FF
    # (mêmes multiplicateurs que sur home_off / away_off).
    scale_h = home_off / max(rating_home["off_rating"], 1e-6)
    scale_a = away_off / max(rating_away["off_rating"], 1e-6)
    mu_home_ff = ortg_home_ff * scale_h * pace_match
    mu_away_ff = ortg_away_ff * scale_a * pace_match

    w = nba_params.get_ff_blend()
    mu_home = (1.0 - w) * mu_home_adj + w * mu_home_ff
    mu_away = (1.0 - w) * mu_away_adj + w * mu_away_ff
    return max(mu_home, 1.0), max(mu_away, 1.0)


# ------------------------------------------
# 6b. Distribution bivariée Normale + probabilités de marché
# ------------------------------------------
def _phi(x):
    """CDF de la loi Normale standard N(0,1)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sigma_diff(sigma_home, sigma_away, rho):
    """Écart-type de la marge (home - away) : Var(X-Y) = VarX + VarY - 2*Cov(X,Y)."""
    variance = sigma_home ** 2 + sigma_away ** 2 - 2.0 * rho * sigma_home * sigma_away
    return math.sqrt(max(variance, 1e-6))


def _sigma_total(sigma_home, sigma_away, rho):
    """Écart-type du total (home + away) : Var(X+Y) = VarX + VarY + 2*Cov(X,Y)."""
    variance = sigma_home ** 2 + sigma_away ** 2 + 2.0 * rho * sigma_home * sigma_away
    return math.sqrt(max(variance, 1e-6))


def prob_moneyline_nba(mu_home, mu_away, sigma_home=None, sigma_away=None, rho=None):
    """P(victoire domicile), P(victoire extérieur) — pas de push : une
    prolongation tranche toujours un score nul en fin de temps réglementaire."""
    sigma_home = nba_params.get_sigma_team() if sigma_home is None else sigma_home
    sigma_away = nba_params.get_sigma_team() if sigma_away is None else sigma_away
    rho = nba_params.get_rho_scores() if rho is None else rho

    sd = _sigma_diff(sigma_home, sigma_away, rho)
    p_domicile = _phi((mu_home - mu_away) / sd)
    return p_domicile, 1.0 - p_domicile


def _prob_ligne_normale(mu, sigma, ligne):
    """P(gagne, push, perdu) pour une variable à valeurs entières (marge ou
    total de points) approximée par N(mu, sigma), avec correction de
    continuité. Lignes entières (ex. spread -6, total 220) : push possible.
    Lignes .5 (ex. -6.5, 220.5) : pas de push, la correction de continuité
    s'annule exactement avec la ligne (cf. commentaire moteur NBA)."""
    if sigma <= 0:
        if mu > ligne:
            return 1.0, 0.0, 0.0
        if mu < ligne:
            return 0.0, 0.0, 1.0
        return 0.0, 1.0, 0.0

    est_entiere = float(ligne).is_integer()
    if est_entiere:
        p_perdu = _phi((ligne - 0.5 - mu) / sigma)
        p_gagne = 1.0 - _phi((ligne + 0.5 - mu) / sigma)
        p_push = max(0.0, 1.0 - p_gagne - p_perdu)
    else:
        p_gagne = 1.0 - _phi((ligne - mu) / sigma)
        p_perdu = 1.0 - p_gagne
        p_push = 0.0
    return p_gagne, p_push, p_perdu


def prob_spread_nba(mu_home, mu_away, ligne_domicile, sigma_home=None, sigma_away=None, rho=None):
    """P(domicile couvre, push, extérieur couvre) pour une ligne de spread
    exprimée du point de vue domicile (ex. ``-5.5`` si domicile favori de
    5.5 pts, ``+3`` si domicile outsider de 3 pts) — convention American
    spread standard (pas de handicap asiatique multi-lignes comme le foot)."""
    sigma_home = nba_params.get_sigma_team() if sigma_home is None else sigma_home
    sigma_away = nba_params.get_sigma_team() if sigma_away is None else sigma_away
    rho = nba_params.get_rho_scores() if rho is None else rho

    mu_diff = mu_home - mu_away
    sd = _sigma_diff(sigma_home, sigma_away, rho)
    # Domicile couvre si marge > -ligne_domicile (ex. ligne -5.5 -> marge > 5.5).
    return _prob_ligne_normale(mu_diff, sd, -ligne_domicile)


def prob_total_nba(mu_home, mu_away, ligne_total, sigma_home=None, sigma_away=None, rho=None):
    """P(over, push, under) pour une ligne de total de points."""
    sigma_home = nba_params.get_sigma_team() if sigma_home is None else sigma_home
    sigma_away = nba_params.get_sigma_team() if sigma_away is None else sigma_away
    rho = nba_params.get_rho_scores() if rho is None else rho

    mu_total = mu_home + mu_away
    st = _sigma_total(sigma_home, sigma_away, rho)
    return _prob_ligne_normale(mu_total, st, ligne_total)


# ------------------------------------------
# 6c. Orchestrateur — moteur complet pour un match
# ------------------------------------------
def calculer_probabilites_match_nba(
    home,
    away,
    date_ref,
    season_year=None,
    lignes_spread=None,
    lignes_total=None,
    force=False,
):
    """Moteur mathématique complet pour un match NBA (`home` vs `away`) à
    `date_ref` (``'YYYY-MM-DD'``) — walk-forward strict, aucune donnée à
    partir de `date_ref` n'est utilisée.

    `lignes_spread` : itérable de lignes côté domicile (ex. ``[-5.5]``).
    `lignes_total` : itérable de lignes de total (ex. ``[224.5]``).

    Retourne un dict avec `mu_home`/`mu_away`, `sigma_home`/`sigma_away`,
    `rho`, les ratings ajustés, le contexte repos/B2B, et les probabilités
    de marché (moneyline, spread par ligne, total par ligne — push géré sur
    lignes entières).
    """
    season_year = season_year or NBA_SEASON
    date_ref = str(date_ref or "")[:10]
    records = _fusionner_logs_saison(season_year, force=force)
    par_equipe = _grouper_records_par_equipe(records)

    half_life = nba_params.get_rating_half_life_jours()
    n_prior = nba_params.get_n_prior()
    blend_gp_plein = nba_params.get_blend_gp_plein()

    # League avg depuis snapshot BRUT (échelle ORtg/DRtg non SoS) — le SoS
    # centre les contributions autour de cette moyenne.
    snap_brut = _snapshot_ligue_decay(par_equipe, date_ref, half_life)
    league_avg = _moyennes_ligue_depuis_snapshot(snap_brut)
    if not league_avg:
        league_avg = {**nba_params.get_league_avg_fallback(), **nba_params.get_ff_league_fallback()}
    snap = _snapshot_ligue_sos(par_equipe, date_ref, half_life, league_avg)
    # Prior N-1 opponent-adjusted (cohérent avec Adj courant) ; repli brut si SoS off
    if nba_params.get_sos_actif():
        prior_n1 = stats_fin_saison_sos_nba(season_year - 1, force=force)
    else:
        prior_n1 = stats_fin_saison_nba(season_year - 1, force=force)

    rating_home = _rating_ajuste_equipe(home, snap, league_avg, prior_n1, n_prior, blend_gp_plein)
    rating_away = _rating_ajuste_equipe(away, snap, league_avg, prior_n1, n_prior, blend_gp_plein)

    games_home_avant = [g for g in par_equipe.get(home, []) if str(g.get("date") or "")[:10] < date_ref]
    games_away_avant = [g for g in par_equipe.get(away, []) if str(g.get("date") or "")[:10] < date_ref]
    home_b2b, home_rest = _contexte_repos_equipe(games_home_avant, date_ref)
    away_b2b, away_rest = _contexte_repos_equipe(games_away_avant, date_ref)
    # Le calendrier prime : les box scores peuvent manquer ou être en retard.
    repos_home_sched = _contexte_repos_schedule_nba(home, date_ref, season_year)
    repos_away_sched = _contexte_repos_schedule_nba(away, date_ref, season_year)
    if repos_home_sched is not None:
        home_b2b, home_rest = repos_home_sched
    if repos_away_sched is not None:
        away_b2b, away_rest = repos_away_sched

    mu_home, mu_away = calculer_mu_points(
        rating_home,
        rating_away,
        league_avg,
        hca=nba_params.get_hca(home),
        home_b2b=home_b2b,
        away_b2b=away_b2b,
        home_rest_jours=home_rest,
        away_rest_jours=away_rest,
        altitude_domicile=nba_params.is_altitude_team(home),
    )
    scale_score = _facteur_scoring_recent_nba(par_equipe, date_ref, league_avg)
    mu_home *= scale_score
    mu_away *= scale_score

    sigma_home = nba_params.get_sigma_team(home)
    sigma_away = nba_params.get_sigma_team(away)
    rho = nba_params.get_rho_scores()
    gp_moyen = (float(rating_home.get("gp") or 0) + float(rating_away.get("gp") or 0)) / 2.0
    if NBA_SIGMA_UNCERTAINTY_ACTIF:
        gp_plein = max(NBA_MODEL_TRUST_GP_PLEIN, 1.0)
        facteur = 1.0 + NBA_SIGMA_GP_EXTRA * max(0.0, 1.0 - min(gp_moyen, gp_plein) / gp_plein)
        sigma_home *= facteur
        sigma_away *= facteur
    if NBA_SD_DIFF_MIN > 0:
        sd = _sigma_diff(sigma_home, sigma_away, rho)
        if sd < NBA_SD_DIFF_MIN:
            scale_sd = NBA_SD_DIFF_MIN / sd
            sigma_home *= scale_sd
            sigma_away *= scale_sd

    p_dom_ml, p_ext_ml = prob_moneyline_nba(mu_home, mu_away, sigma_home, sigma_away, rho)

    spreads = {}
    for ligne in (lignes_spread or []):
        p_dom, p_push, p_ext = prob_spread_nba(mu_home, mu_away, ligne, sigma_home, sigma_away, rho)
        spreads[ligne] = {"domicile": round(p_dom, 4), "push": round(p_push, 4), "exterieur": round(p_ext, 4)}

    totals = {}
    for ligne in (lignes_total or []):
        p_over, p_push, p_under = prob_total_nba(mu_home, mu_away, ligne, sigma_home, sigma_away, rho)
        totals[ligne] = {"over": round(p_over, 4), "push": round(p_push, 4), "under": round(p_under, 4)}

    return appliquer_simulations_nba(
        {
            "home": home,
            "away": away,
            "date": date_ref,
            "mu_home": round(mu_home, 2),
            "mu_away": round(mu_away, 2),
            "sigma_home": sigma_home,
            "sigma_away": sigma_away,
            "rho": rho,
            "rating_home": rating_home,
            "rating_away": rating_away,
            "home_b2b": home_b2b,
            "away_b2b": away_b2b,
            "home_rest_jours": home_rest,
            "away_rest_jours": away_rest,
            "scoring_scale": round(scale_score, 4),
            "mu_home_raw": round(mu_home, 2),
            "mu_away_raw": round(mu_away, 2),
            "moneyline": {"domicile": round(p_dom_ml, 4), "exterieur": round(p_ext_ml, 4)},
            "spread": spreads,
            "total": totals,
        },
        lignes_spread=lignes_spread,
        lignes_total=lignes_total,
    )


# ==========================================
# 7. INTEGRATION THE ODDS API (basketball_nba, Pinnacle) + DEVIG + SHRINK
# ==========================================
def _cle_nom_odds_nba(nom):
    """Normalise un nom d'équipe Odds API pour comparaison fuzzy (accents/casse)."""
    if not nom:
        return ""
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in str(nom)).split())


def _resoudre_tricode_depuis_nom_odds(nom_api):
    """Résout un nom Odds API ('Los Angeles Lakers') vers notre tricode interne
    ('LAL'), ou ``None`` si inconnu (déclenche un log de mapping manquant)."""
    if not nom_api:
        return None
    for tricode, full in NBA_TEAMS_MAPPING.items():
        if full == nom_api:
            return tricode
    cle = _cle_nom_odds_nba(nom_api)
    for tricode, full in NBA_TEAMS_MAPPING.items():
        if _cle_nom_odds_nba(full) == cle:
            return tricode
        for alias in _NBA_ODDS_ALIASES.get(tricode, []):
            if _cle_nom_odds_nba(alias) == cle:
                return tricode
    return None


def _parse_pinnacle_game_nba(game):
    """Parse un événement Odds API (`basketball_nba`) → dict cotes Pinnacle
    indexé par tricode interne, ou ``None`` si équipes non résolues / pas de
    cotes Pinnacle h2h disponibles.

    ``spreads`` : ``{ligne_domicile: {"home": cote, "away": cote}}`` — la
    ligne est déjà exprimée du point de vue domicile (convention identique à
    `prob_spread_nba`). ``totals`` : ``{ligne: {"over": cote, "under": cote}}``.
    """
    home_tri = _resoudre_tricode_depuis_nom_odds(game.get("home_team"))
    away_tri = _resoudre_tricode_depuis_nom_odds(game.get("away_team"))
    if not home_tri or not away_tri:
        return None

    parsed = {
        "home": home_tri,
        "away": away_tri,
        "spreads": {},
        "totals": {},
        "event_id": game.get("id"),
        "commence_time": game.get("commence_time"),
        "date_utc": game.get("commence_time"),
    }
    for bookmaker in game.get("bookmakers", []):
        if bookmaker.get("key") != "pinnacle":
            continue
        for market in bookmaker.get("markets", []):
            key = market.get("key")
            outcomes = market.get("outcomes", [])
            if key == "h2h":
                for o in outcomes:
                    tri = _resoudre_tricode_depuis_nom_odds(o.get("name"))
                    if tri == home_tri:
                        parsed["cote_1"] = float(o["price"])
                    elif tri == away_tri:
                        parsed["cote_2"] = float(o["price"])
            elif key == "spreads":
                ligne_home, prix_home, prix_away = None, None, None
                for o in outcomes:
                    tri = _resoudre_tricode_depuis_nom_odds(o.get("name"))
                    if tri == home_tri:
                        ligne_home = o.get("point")
                        prix_home = o.get("price")
                    elif tri == away_tri:
                        prix_away = o.get("price")
                if ligne_home is not None and prix_home and prix_away:
                    parsed["spreads"][round(float(ligne_home), 1)] = {
                        "home": float(prix_home), "away": float(prix_away),
                    }
            elif key == "totals":
                for o in outcomes:
                    point = o.get("point")
                    if point is None:
                        continue
                    ligne = round(float(point), 1)
                    side = "over" if str(o.get("name", "")).strip().lower() == "over" else "under"
                    parsed["totals"].setdefault(ligne, {})[side] = float(o["price"])

    if "cote_1" not in parsed or "cote_2" not in parsed:
        return None
    return parsed


def _traiter_quota_odds_api_nba(response):
    """Log le quota mensuel Odds API et alerte Telegram si seuil bas (partagé
    avec les autres bots du repo, mais loggé/alerté côté canal NBA)."""
    restant_raw = response.headers.get("x-requests-remaining")
    if restant_raw is None:
        return
    try:
        restant = int(restant_raw)
        utilise = int(response.headers.get("x-requests-used", "0"))
    except ValueError:
        return
    log_nba(f"📊 Odds API quota : {restant} restantes ({utilise} utilisées ce mois)")
    if restant > NBA_ODDS_QUOTA_ALERT:
        _odds_quota_state_nba["derniere_alerte"] = None
        return
    now = datetime.now()
    last = _odds_quota_state_nba.get("derniere_alerte")
    if last and (now - last).total_seconds() < 6 * 3600:
        return
    _odds_quota_state_nba["derniere_alerte"] = now
    envoyer_alerte_systeme_nba(
        f"⚠️ **QUOTA ODDS API BAS**\n\nIl reste **{restant}** requêtes ce mois (seuil {NBA_ODDS_QUOTA_ALERT})."
    )


def fetch_all_pinnacle_odds_nba():
    """Cotes Pinnacle NBA (régulière ± présaison) — 1 requête Odds API / sport.

    Sports : ``basketball_nba`` + optionnellement ``basketball_nba_preseason``
    (``NBA_ODDS_INCLUDE_PRESEASON``, utile pour smoke paper avant tip-off).
    """
    if not ODDS_API_KEY:
        return {}
    sports = ["basketball_nba"]
    if NBA_ODDS_INCLUDE_PRESEASON:
        sports.append("basketball_nba_preseason")
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu",
        "markets": "h2h,spreads,totals",
        "bookmakers": "pinnacle",
        "oddsFormat": "decimal",
    }
    cache = {}
    non_resolus = set()
    counts = {}
    try:
        for sport in sports:
            url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
            response = requests.get(url, params=params, timeout=15)
            _traiter_quota_odds_api_nba(response)
            if response.status_code != 200:
                log_nba(f"⚠️ Odds API {sport} : HTTP {response.status_code}", level="warning")
                counts[sport] = 0
                continue
            n_avant = len(cache)
            for game in response.json() or []:
                parsed = _parse_pinnacle_game_nba(game)
                if parsed:
                    parsed["odds_sport"] = sport
                    parsed["preseason"] = sport.endswith("_preseason")
                    # Présaison ne doit pas écraser un éventuel slot régulière homonyme
                    cle = (parsed["home"], parsed["away"])
                    if cle in cache and cache[cle].get("preseason") and not parsed["preseason"]:
                        cache[cle] = parsed
                    elif cle not in cache:
                        cache[cle] = parsed
                else:
                    for nom in (game.get("home_team"), game.get("away_team")):
                        if nom and _resoudre_tricode_depuis_nom_odds(nom) is None:
                            non_resolus.add(nom)
            counts[sport] = len(cache) - n_avant
        if non_resolus:
            log_nba(f"⚠️ Noms Odds API NBA non mappés : {', '.join(sorted(non_resolus))}", level="warning")
        detail = ", ".join(f"{k.split('_')[-1]}={v}" for k, v in counts.items())
        log_nba(f"📡 Odds API NBA : {len(cache)} match(s) Pinnacle indexés ({detail})")
        return cache
    except Exception as e:
        log_nba(f"⚠️ Erreur Odds API NBA : {e}", level="warning")
        return cache


def get_odds_for_match_nba(home_tricode, away_tricode, odds_cache=None, log_si_absent=False):
    """Retourne les cotes Pinnacle pour un match (depuis le cache ou une
    requête dédiée si `odds_cache` est ``None``)."""
    if odds_cache is None:
        odds_cache = fetch_all_pinnacle_odds_nba()
    hit = odds_cache.get((home_tricode, away_tricode))
    if not hit and log_si_absent:
        log_nba(f"⚠️ Pas de cotes Pinnacle : {away_tricode} @ {home_tricode}", level="warning")
    return hit


def _poids_confiance_modele_nba(gp_moyen_match):
    """Confiance modèle croissante avec le volume de données saison (rampe
    linéaire trust_min → trust_max jusqu'à `NBA_MODEL_TRUST_GP_PLEIN` GP
    moyen/match) — le reste du poids va à la probabilité no-vig Pinnacle."""
    if NBA_MODEL_TRUST_GP_PLEIN <= 0:
        return NBA_MODEL_TRUST_MAX
    gp = max(gp_moyen_match or 0.0, 0.0)
    ramp = min(1.0, gp / NBA_MODEL_TRUST_GP_PLEIN)
    return NBA_MODEL_TRUST_MIN + (NBA_MODEL_TRUST_MAX - NBA_MODEL_TRUST_MIN) * ramp


def _blend_proba_marche_nba(p_model_a, p_model_b, cote_a, cote_b, poids_modele):
    """Blend probabilité modèle / no-vig marché (Shin 2-way), renormalisé à 1."""
    p_mkt_a, p_mkt_b = proba_no_vig_shin_2way(cote_a, cote_b)
    if p_mkt_a is None or p_mkt_b is None:
        return p_model_a, p_model_b
    p_a = poids_modele * p_model_a + (1.0 - poids_modele) * p_mkt_a
    p_b = poids_modele * p_model_b + (1.0 - poids_modele) * p_mkt_b
    total = p_a + p_b
    if total <= 0:
        return p_model_a, p_model_b
    return p_a / total, p_b / total


def _blend_avec_push_nba(p_win_model, p_push_model, p_loss_model, cote_win, cote_loss, poids_modele):
    """Blend modèle/marché pour un marché à 3 issues (win/push/loss, spread ou
    total sur ligne entière) : le marché (2 prix, sans push explicite) blend
    la probabilité *conditionnelle* win/loss (hors push) ; `p_push` reste
    celui du modèle (Pinnacle ne cote pas le push séparément)."""
    denom = p_win_model + p_loss_model
    if denom <= 0:
        return p_win_model, p_push_model, p_loss_model
    p_win_cond, p_loss_cond = p_win_model / denom, p_loss_model / denom
    p_win_mkt, p_loss_mkt = proba_no_vig_shin_2way(cote_win, cote_loss)
    if p_win_mkt is None:
        return p_win_model, p_push_model, p_loss_model
    p_win_blend = poids_modele * p_win_cond + (1.0 - poids_modele) * p_win_mkt
    p_loss_blend = poids_modele * p_loss_cond + (1.0 - poids_modele) * p_loss_mkt
    s = p_win_blend + p_loss_blend
    if s <= 0:
        return p_win_model, p_push_model, p_loss_model
    scale = 1.0 - p_push_model
    return (p_win_blend / s) * scale, p_push_model, (p_loss_blend / s) * scale


def shrink_probabilites_vers_marche_nba(probas, cotes_match, gp_moyen_match):
    """Réduit la sur-confiance du modèle en le mélangeant avec la probabilité
    no-vig Pinnacle (Shin 2-way), pondéré par la maturité de l'échantillon
    saison (`gp_moyen_match`) — pattern `shrink_cotes_vers_marche` NHL.
    `mu_home`/`mu_away` restent purs modèle (calibration MLE inchangée)."""
    if not NBA_MARCHE_SHRINK_ACTIF or not cotes_match:
        return probas
    poids = _poids_confiance_modele_nba(gp_moyen_match)
    resultat = copy.deepcopy(probas)

    if "cote_1" in cotes_match and "cote_2" in cotes_match:
        p_dom, p_ext = _blend_proba_marche_nba(
            probas["moneyline"]["domicile"], probas["moneyline"]["exterieur"],
            cotes_match["cote_1"], cotes_match["cote_2"], poids,
        )
        resultat["moneyline"] = {"domicile": round(p_dom, 4), "exterieur": round(p_ext, 4)}

    for ligne, prix in cotes_match.get("spreads", {}).items():
        probs_ligne = probas.get("spread", {}).get(ligne)
        if not probs_ligne or "home" not in prix or "away" not in prix:
            continue
        p_dom, p_push, p_ext = _blend_avec_push_nba(
            probs_ligne["domicile"], probs_ligne["push"], probs_ligne["exterieur"],
            prix["home"], prix["away"], poids,
        )
        resultat.setdefault("spread", {})[ligne] = {
            "domicile": round(p_dom, 4), "push": round(p_push, 4), "exterieur": round(p_ext, 4),
        }

    for ligne, prix in cotes_match.get("totals", {}).items():
        probs_ligne = probas.get("total", {}).get(ligne)
        if not probs_ligne or "over" not in prix or "under" not in prix:
            continue
        p_over, p_push, p_under = _blend_avec_push_nba(
            probs_ligne["over"], probs_ligne["push"], probs_ligne["under"],
            prix["over"], prix["under"], poids,
        )
        resultat.setdefault("total", {})[ligne] = {
            "over": round(p_over, 4), "push": round(p_push, 4), "under": round(p_under, 4),
        }

    return resultat


# ==========================================
# 8. EDGE / KELLY / SELECTION DES CANDIDATS
# ==========================================
def _edge_minimum_dynamique_nba(gp_moyen, marche=None):
    """Edge minimum majoré en début de saison (échantillon faible = incertitude
    modèle plus grande), rampe linéaire jusqu'à `NBA_EDGE_DYNAMIQUE_GP_PLEIN`
    GP moyen/match — pattern `_edge_minimum_dynamique` NHL.

    `marche` : si ``SPREAD``, applique aussi `NBA_EDGE_MIN_SPREAD` (plancher
    plus haut — CLV backtest plus faible sur ce marché).
    """
    base = NBA_EDGE_MIN
    if (marche or "").upper() == "SPREAD" and NBA_EDGE_MIN_SPREAD > 0:
        base = max(base, NBA_EDGE_MIN_SPREAD)
    if not NBA_EDGE_DYNAMIQUE_ACTIF or NBA_EDGE_DYNAMIQUE_GP_PLEIN <= 0:
        return base
    gp = max(gp_moyen or 0.0, 0.0)
    ramp = max(0.0, 1.0 - min(gp, NBA_EDGE_DYNAMIQUE_GP_PLEIN) / NBA_EDGE_DYNAMIQUE_GP_PLEIN)
    return base + NBA_EDGE_DYNAMIQUE_EXTRA * ramp


def calculate_kelly_nba(
    true_prob, book_odds, bankroll, kelly_mult=1.0, gp_moyen=None,
    edge_min_override=None, marche=None, p_lose=None, cote_opposee=None, p_marche=None,
):
    """Kelly fractionnel + cap % bankroll (pattern NHL).

    ``p_lose`` : proba de perte hors push (spread/total). Si fourni, on
    renormalise win/(win+lose) pour ne pas traiter le push comme une perte.
    Edge vs no-vig Shin si ``NBA_EDGE_NOVIG`` et cote opposée / ``p_marche``.
    ``NBA_EDGE_MAX`` : rejette les edges trop hauts (surconfiance).
    """
    if book_odds is None or book_odds <= 1.0 or true_prob is None or true_prob <= 0.01:
        return None
    if p_lose is not None:
        try:
            p_l = float(p_lose)
        except (TypeError, ValueError):
            return None
        denom = true_prob + p_l
        if denom <= 0.01:
            return None
        p_eff = true_prob / denom
    else:
        p_eff = true_prob
    if p_eff >= 0.99:
        return None
    p_ref = 1.0 / book_odds
    if p_marche is not None:
        try:
            p_ref = float(p_marche)
        except (TypeError, ValueError):
            p_ref = 1.0 / book_odds
    elif NBA_EDGE_NOVIG and cote_opposee:
        p_nv, _ = proba_no_vig_shin_2way(book_odds, cote_opposee)
        if p_nv is not None:
            p_ref = p_nv
    edge = p_eff - p_ref
    edge_min = _edge_minimum_dynamique_nba(gp_moyen, marche=marche)
    if edge_min_override is not None:
        edge_min = max(edge_min, float(edge_min_override))
    if edge <= edge_min:
        return None
    if NBA_EDGE_MAX > 0 and edge > NBA_EDGE_MAX:
        return None
    b = book_odds - 1.0
    fraction_kelly = NBA_KELLY_FRACTION * max(kelly_mult, 0.0)
    safe_kelly = ((b * p_eff - (1.0 - p_eff)) / b) * fraction_kelly
    mise_brute = bankroll * safe_kelly
    if NBA_MISE_MAX_PCT > 0:
        mise = round(min(mise_brute, bankroll * (NBA_MISE_MAX_PCT / 100.0)), 2)
    else:
        mise = round(mise_brute, 2)
    if mise <= 0:
        return None
    pct_effectif = round((mise / bankroll) * 100, 2) if bankroll > 0 else 0.0
    return {"edge": round(edge * 100, 2), "pct_bankroll": pct_effectif, "mise": mise}


def _construire_candidats_pari_nba(m, probas, cotes_match, bankroll, gp_moyen=None, kelly_mult=1.0):
    """Évalue SPREAD / TOTAL selon `NBA_MARCHES_ACTIFS`, à partir des
    probabilités déjà shrink (`shrink_probabilites_vers_marche_nba`) et des
    cotes Pinnacle (`get_odds_for_match_nba`). Le moneyline n'est jamais un candidat."""
    candidats = []
    kelly_kw = dict(bankroll=bankroll, kelly_mult=kelly_mult, gp_moyen=gp_moyen)
    skip_total = abs(float(probas.get("delta_total_absences") or 0.0)) > NBA_TOTAL_SKIP_ABS_PTS

    def _ajouter(marche, type_pari, inv, cote_book, cote_vraie):
        if not inv:
            return
        candidats.append({
            "type": type_pari, "inv": inv, "cote_book": cote_book, "cote_vraie": cote_vraie, "marche": marche,
        })

    if "SPREAD" in NBA_MARCHES_ACTIFS:
        for ligne, prix in cotes_match.get("spreads", {}).items():
            probs_ligne = probas.get("spread", {}).get(ligne)
            if not probs_ligne:
                continue
            p_h, p_a = probs_ligne["domicile"], probs_ligne["exterieur"]
            if "home" in prix:
                inv = calculate_kelly_nba(
                    p_h, prix["home"], marche="SPREAD", p_lose=p_a,
                    cote_opposee=prix.get("away"), **kelly_kw,
                )
                _ajouter("SPREAD", f"{m['home']} {ligne:+g}", inv, prix["home"], round(1 / max(p_h, 0.001), 2))
            if "away" in prix:
                inv = calculate_kelly_nba(
                    p_a, prix["away"], marche="SPREAD", p_lose=p_h,
                    cote_opposee=prix.get("home"), **kelly_kw,
                )
                _ajouter("SPREAD", f"{m['away']} {-ligne:+g}", inv, prix["away"], round(1 / max(p_a, 0.001), 2))

    if "TOTAL" in NBA_MARCHES_ACTIFS and not skip_total:
        for ligne, prix in cotes_match.get("totals", {}).items():
            probs_ligne = probas.get("total", {}).get(ligne)
            if not probs_ligne:
                continue
            p_o, p_u = probs_ligne["over"], probs_ligne["under"]
            if "over" in prix:
                inv = calculate_kelly_nba(
                    p_o, prix["over"], marche="TOTAL", p_lose=p_u,
                    cote_opposee=prix.get("under"), **kelly_kw,
                )
                _ajouter("TOTAL", f"OVER {ligne:g}", inv, prix["over"], round(1 / max(p_o, 0.001), 2))
            if "under" in prix:
                inv = calculate_kelly_nba(
                    p_u, prix["under"], marche="TOTAL", p_lose=p_o,
                    cote_opposee=prix.get("over"), **kelly_kw,
                )
                _ajouter("TOTAL", f"UNDER {ligne:g}", inv, prix["under"], round(1 / max(p_u, 0.001), 2))
    return candidats


def _choisir_meilleur_pari_nba(candidats):
    best, max_edge = None, 0.0
    for cand in candidats:
        inv = cand.get("inv")
        if inv and inv["edge"] > max_edge:
            max_edge = inv["edge"]
            best = cand
    return best


def _selectionner_paris_nba(candidats):
    """Sélection des paris à prendre.

    - ``NBA_TOUS_CANDIDATS_ACTIF=false`` : 1 seul pari (max-edge du match)
    - ``true`` (paper) : **au plus 1 pari par marché** (meilleur SPREAD,
      meilleur TOTAL) — jamais plusieurs lignes OVER/UNDER
      ou handicaps sur le même match.
    """
    if not candidats:
        return []
    if not NBA_TOUS_CANDIDATS_ACTIF:
        best = _choisir_meilleur_pari_nba(candidats)
        return [best] if best else []
    meilleurs = {}
    for cand in candidats:
        marche = (cand.get("marche") or "").upper() or "?"
        inv = cand.get("inv")
        if not inv:
            continue
        prev = meilleurs.get(marche)
        if prev is None or float(inv.get("edge") or 0) > float(prev["inv"].get("edge") or 0):
            meilleurs[marche] = cand
    ordre = ["SPREAD", "TOTAL"]
    out = [meilleurs[m] for m in ordre if m in meilleurs]
    for m, cand in meilleurs.items():
        if m not in ordre:
            out.append(cand)
    return out


# ==========================================
# 9. JOURNAL DE TRADING, TELEGRAM & BOUCLE LIVE
# ==========================================
def _cle_dedup_marche_nba(game_id, marche):
    """Clé mémoire / anti-doublon : 1 entrée par (match, marché), pas par ligne."""
    return f"{game_id}|{(marche or '').upper()}"


def _acquerir_verrou_instance_nba():
    """Empêche 2 Always-on / Run simultanés (cause principale des doublons ~1 min)."""
    global _lock_fd_nba
    try:
        _lock_fd_nba = open(FICHIER_LOCK_NBA, "a+", encoding="utf-8")
        if os.name == "posix":
            import fcntl
            fcntl.flock(_lock_fd_nba.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            # Windows : best-effort via fichier pid (PA = Linux).
            _lock_fd_nba.seek(0)
            existing = (_lock_fd_nba.read() or "").strip()
            if existing and existing.isdigit():
                # Autre PID local — on n'abort pas en dev Windows.
                pass
        _lock_fd_nba.seek(0)
        _lock_fd_nba.truncate()
        _lock_fd_nba.write(str(os.getpid()))
        _lock_fd_nba.flush()
        log_nba(f"🔒 Verrou instance NBA acquis → {FICHIER_LOCK_NBA} (pid {os.getpid()})")
        return True
    except OSError as e:
        log_nba(
            f"❌ Autre instance nba_sniper déjà active ({FICHIER_LOCK_NBA}) : {e}. "
            f"Arrêt pour éviter les paris en double — vérifie les Always-on PA.",
            level="error",
        )
        return False


def _marche_depuis_type_pari_nba(type_pari):
    tp = str(type_pari or "").strip().upper()
    if tp.startswith("VICTOIRE"):
        return "ML"
    if tp.startswith("OVER") or tp.startswith("UNDER"):
        return "TOTAL"
    return "SPREAD"


def _compter_marche_journal_nba(game_id, marche) -> int:
    if not os.path.isfile(FICHIER_JOURNAL_NBA):
        return 0
    prefix = f"{game_id}|"
    marche_u = (marche or "").upper()
    n = 0
    try:
        with open(FICHIER_JOURNAL_NBA, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                idm = str(row.get("ID_Match") or "")
                if not idm.startswith(prefix):
                    continue
                if _marche_depuis_type_pari_nba(row.get("Pari") or idm.split("|", 1)[-1]) == marche_u:
                    n += 1
    except OSError:
        return 0
    return n


def reserver_marche_nba(game_id, marche) -> bool:
    """Réserve le marché sous verrou fichier — False si déjà pris (anti-race multi-process)."""
    cle = _cle_dedup_marche_nba(game_id, marche)
    if cle in _marches_reserves_cycle_nba:
        return False
    os.makedirs(os.path.dirname(FICHIER_MEMOIRE_NBA) or ".", exist_ok=True)
    with open(FICHIER_MEMOIRE_NBA, "a+", encoding="utf-8") as f:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        lignes = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        if cle in lignes or _compter_marche_journal_nba(game_id, marche) > 0:
            return False
        f.write(cle + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    _marches_reserves_cycle_nba.add(cle)
    return True


def _lire_journal_nba():
    if not os.path.isfile(FICHIER_JOURNAL_NBA):
        return []
    with open(FICHIER_JOURNAL_NBA, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ecrire_journal_nba(rows, publier=True):
    """Écriture atomique (tmp + replace) — évite CSV tronqué si crash mid-write."""
    path = FICHIER_JOURNAL_NBA
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=JOURNAL_COLONNES_NBA, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    if publier:
        publier_journal_dashboard_nba()


def _dedupliquer_journal_nba():
    """Supprime les doublons exacts (même ID_Match) et 2ᵉ+ pari du même marché."""
    rows = _lire_journal_nba()
    if not rows:
        return
    kept_id, kept_marche, out, n_drop = set(), set(), [], 0
    for row in rows:
        idm = str(row.get("ID_Match") or "")
        gid = idm.split("|", 1)[0]
        marche = _marche_depuis_type_pari_nba(row.get("Pari") or (idm.split("|", 1)[-1] if "|" in idm else ""))
        cle_m = _cle_dedup_marche_nba(gid, marche)
        if idm in kept_id or cle_m in kept_marche:
            n_drop += 1
            continue
        kept_id.add(idm)
        kept_marche.add(cle_m)
        out.append(row)
    if n_drop <= 0:
        return
    _ecrire_journal_nba(out)
    log_nba(f"🧹 Journal dédupliqué — {n_drop} ligne(s) en double retirée(s)")


def _chemin_miroir_static_nba() -> str:
    """Cible du miroir static PA : ``~/journal_trading_nba.csv``.

    Sur PythonAnywhere, ``https://…/data/<fichier>`` sert souvent ``~/<fichier>``
    (home), pas ``~/data/<fichier>`` — même pattern que NHL / foot.
    """
    return os.path.join(os.path.expanduser("~"), JOURNAL_NOM_NBA)


def _migrer_colonnes_journal_nba():
    """Réécrit le journal si de nouvelles colonnes ont été ajoutées."""
    if not os.path.isfile(FICHIER_JOURNAL_NBA):
        return
    rows = _lire_journal_nba()
    if not rows:
        return
    missing = [c for c in JOURNAL_COLONNES_NBA if c not in rows[0]]
    if not missing:
        return
    for row in rows:
        for c in missing:
            row.setdefault(c, "")
    _ecrire_journal_nba(rows, publier=False)
    log_nba(f"📄 Journal NBA migré — colonnes ajoutées : {', '.join(missing)}")


def assurer_journal_nba_existe():
    """Crée le CSV journal (header seul) s'il n'existe pas, et miroir static PA."""
    if os.path.isfile(FICHIER_JOURNAL_NBA):
        _migrer_colonnes_journal_nba()
        return FICHIER_JOURNAL_NBA
    if not os.path.isfile(FICHIER_JOURNAL_NBA):
        try:
            parent = os.path.dirname(FICHIER_JOURNAL_NBA) or "."
            if parent and parent != ".":
                os.makedirs(parent, exist_ok=True)
            with open(FICHIER_JOURNAL_NBA, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=JOURNAL_COLONNES_NBA)
                writer.writeheader()
            log_nba(f"📄 Journal NBA créé (vide) → {FICHIER_JOURNAL_NBA}")
        except OSError as e:
            log_nba(f"⚠️ Impossible de créer le journal NBA : {e}", level="warning")
            return FICHIER_JOURNAL_NBA
    # Toujours republier / miroir (même si le CSV existait déjà dans ~/data/)
    publier_journal_dashboard_nba()
    return FICHIER_JOURNAL_NBA


def publier_projections_nba(fiches: list) -> None:
    """Écrit les fiches du cycle pour le dashboard (canonique + miroir static)."""
    if not NBA_FICHE_ACTIF:
        return
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n": len(fiches),
        "fiches": fiches,
    }
    try:
        parent = os.path.dirname(FICHIER_PROJECTIONS_NBA)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = FICHIER_PROJECTIONS_NBA + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, FICHIER_PROJECTIONS_NBA)
    except OSError as e:
        log_nba(f"⚠️ Projections NBA non écrites : {e}", level="warning")
        return
    miroir = os.path.join(os.path.expanduser("~"), PROJECTIONS_NOM_NBA)
    try:
        if os.path.abspath(miroir) != os.path.abspath(FICHIER_PROJECTIONS_NBA):
            shutil.copy2(FICHIER_PROJECTIONS_NBA, miroir)
    except OSError as e:
        log_nba(f"⚠️ Miroir projections static échoué : {e}", level="warning")
    log_nba(f"🖼️ Fiches projection NBA → {FICHIER_PROJECTIONS_NBA} ({len(fiches)} match(s))")


def publier_journal_dashboard_nba():
    """Rend le journal visible pour Streamlit via l'URL PA ``/data/...``.

    Canonique : ``~/data/journal_trading_nba.csv``.
    Miroir : ``~/journal_trading_nba.csv`` (static PA pointe souvent sur ``~/``).
    Hors PA : upload FTP optionnel vers les deux emplacements.
    """
    if not os.path.exists(FICHIER_JOURNAL_NBA):
        return

    if os.path.isdir(PA_DATA_DIR) and FICHIER_JOURNAL_NBA.startswith(PA_DATA_DIR):
        legacy = _chemin_miroir_static_nba()
        try:
            if os.path.abspath(FICHIER_JOURNAL_NBA) != os.path.abspath(legacy):
                shutil.copy2(FICHIER_JOURNAL_NBA, legacy)
                log_nba(f"📄 Journal NBA miroir static → {legacy}")
        except OSError as e:
            log_nba(f"⚠️ Miroir journal static (~/) échoué : {e}", level="warning")
        return

    ftp_user = os.environ.get("PA_FTP_USER", "")
    ftp_pass = os.environ.get("PA_FTP_PASSWORD", "")
    if not ftp_user or not ftp_pass:
        return
    import ftplib
    ftp_host = os.environ.get("PA_FTP_HOST", "ftp.pythonanywhere.com")
    remote_dir = os.environ.get("PA_FTP_REMOTE_DIR", "/home/chienblanc/data")
    remote_name = os.path.basename(FICHIER_JOURNAL_NBA)
    try:
        with ftplib.FTP(ftp_host, timeout=30) as ftp:
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(remote_dir)
            with open(FICHIER_JOURNAL_NBA, "rb") as f:
                ftp.storbinary(f"STOR {remote_name}", f)
            # Miroir home (static /data/ → ~/)
            try:
                ftp.cwd("/home/chienblanc")
                with open(FICHIER_JOURNAL_NBA, "rb") as f:
                    ftp.storbinary(f"STOR {remote_name}", f)
            except Exception:
                pass
        log_nba(f"📤 Journal NBA uploadé → {ftp_host} ({remote_name} + miroir ~/)")
    except Exception as e:
        log_nba(f"⚠️ Upload FTP journal NBA échoué : {e}", level="warning")


def enregistrer_transaction_nba(
    id_match, ext, dom, type_pari, vraie_cote_pari, investissement, cote_bookmaker,
    mu_ext=None, mu_dom=None, b2b_ext=False, b2b_dom=False,
    lineups_confirmes=True, impact_abs_ext=0.0, impact_abs_dom=0.0, absences="",
    mu_ext_raw=None, mu_dom_raw=None, ligne_spread=None, ligne_total=None, move_pct=None,
):
    fichier_existe = os.path.isfile(FICHIER_JOURNAL_NBA)
    row = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ID_Match": id_match,
        "Exterieur": ext,
        "Domicile": dom,
        "Pari": type_pari,
        "Vraie_Cote_Bot": vraie_cote_pari,
        "Cote_Prise": cote_bookmaker,
        "Cote_CLV": cote_bookmaker,
        "Mu_Ext": mu_ext,
        "Mu_Dom": mu_dom,
        "Edge(%)": investissement["edge"],
        "Risque(%)": investissement["pct_bankroll"],
        "Mise_€": investissement["mise"],
        "Statut": "EN ATTENTE",
        "P&L": "0.00",
        "B2B_Ext": "OUI" if b2b_ext else "NON",
        "B2B_Dom": "OUI" if b2b_dom else "NON",
        "Confiance_Kelly": 1.0,
        "Lineups_Confirmes": "OUI" if lineups_confirmes else "NON",
        "Impact_Abs_Ext": impact_abs_ext,
        "Impact_Abs_Dom": impact_abs_dom,
        "Absences": absences or "",
        "CLV_OK": "NON",
        "Mu_Ext_Raw": mu_ext_raw if mu_ext_raw is not None else "",
        "Mu_Dom_Raw": mu_dom_raw if mu_dom_raw is not None else "",
        "Ligne_Spread": ligne_spread if ligne_spread is not None else "",
        "Ligne_Total": ligne_total if ligne_total is not None else "",
        "Move_Pct": move_pct if move_pct is not None else "",
    }
    rows = _lire_journal_nba() if fichier_existe else []
    rows.append(row)
    _ecrire_journal_nba(rows)


def envoyer_alerte_systeme_nba(message):
    if not NBA_TELEGRAM_TOKEN or not NBA_TELEGRAM_CHAT_ID:
        log_nba(f"⚠️ Alerte système NBA (Telegram absent) : {message}", level="warning")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{NBA_TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": NBA_TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as e:
        log_nba(f"⚠️ Erreur Telegram système NBA : {e}", level="warning")


def _txt_alerte_nba(valeur) -> str:
    """Texte d'alerte sans balisage : un underscore ne doit pas casser l'envoi."""
    if valeur is None:
        return "n/d"
    texte = str(valeur).replace("\n", " ").strip()
    return texte or "n/d"


def _fmt_cote_alerte_nba(valeur) -> str:
    try:
        cote = float(valeur)
    except (TypeError, ValueError):
        return "n/d"
    if cote <= 1.0:
        return "n/d"
    return f"{cote:.2f}"


def _fmt_nb_alerte_nba(valeur, decimales=1, signe=False) -> str:
    try:
        nombre = float(valeur)
    except (TypeError, ValueError):
        return "n/d"
    if signe:
        return f"{nombre:+.{decimales}f}"
    return f"{nombre:.{decimales}f}"


def _proba_pct_alerte_nba(cote) -> str:
    try:
        cote_f = float(cote)
    except (TypeError, ValueError):
        return "n/d"
    if cote_f <= 1.0:
        return "n/d"
    return f"{100.0 / cote_f:.1f}%"


def _tip_paris_nba(date_utc) -> str:
    tip = _parse_utc_nba(date_utc)
    if tip is None:
        return "n/d"
    try:
        local = tip.astimezone(ZoneInfo("Europe/Paris"))
    except Exception:
        return "n/d"
    return local.strftime("%d/%m %H:%M") + " Paris"


def _oui_non_alerte_nba(valeur) -> str:
    if valeur is None:
        return "n/d"
    return "OUI" if bool(valeur) else "NON"


def _absences_lisibles_nba(detail) -> str:
    if detail is None:
        return "n/d"
    texte = str(detail).strip()
    if not texte:
        return "aucune"
    groupes: dict[str, list[str]] = {}
    ordre: list[str] = []
    for morceau in texte.split(";"):
        morceau = morceau.strip()
        if not morceau:
            continue
        match = re.match(r"^([A-Za-z]{2,3}):(.+?)(?:\([^)]*\))?$", morceau)
        if not match:
            equipe, nom = "", morceau
        else:
            equipe, nom = match.group(1).upper(), match.group(2).strip()
        court = nom.split()[-1] if nom.split() else nom
        cle = equipe or "?"
        if cle not in groupes:
            groupes[cle] = []
            ordre.append(cle)
        groupes[cle].append(court)
    morceaux = []
    for cle in ordre:
        noms = ", ".join(groupes[cle])
        morceaux.append(noms if cle == "?" else f"{cle} {noms}")
    return " ; ".join(morceaux) if morceaux else "aucune"


def _ligne_pari_alerte_nba(type_pari, ext, dom):
    """Lit le côté et la ligne depuis le libellé déjà retenu (OVER 219.5, NOP +4.5)."""
    brut = str(type_pari or "").strip()
    haut = brut.upper()
    if haut.startswith("OVER") or haut.startswith("UNDER"):
        morceaux = brut.split()
        ligne = morceaux[1] if len(morceaux) > 1 else None
        return "TOTAL", morceaux[0].upper(), ligne
    match = re.match(r"^(\S+)\s+([+-]?\d+(?:\.\d+)?)$", brut)
    if not match:
        return "SPREAD", None, None
    equipe, ligne = match.group(1), match.group(2)
    if equipe not in (str(ext), str(dom)):
        return "SPREAD", equipe, ligne
    return "SPREAD", equipe, ligne


def construire_message_alerte_nba(
    ext, dom, vraie_cote_pari, investissement, type_pari, dry_run=False,
    cote_pinnacle=None, marche=None, date_utc=None,
    mu_ext=None, mu_dom=None, b2b_ext=None, b2b_dom=None,
    lineups_confirmes=None, absences=None,
    impact_abs_ext=None, impact_abs_dom=None,
    ligne_spread=None, ligne_total=None, move_pct=None, p_novig=None,
):
    """Construit le texte Telegram d'un pari NBA, sans envoi réseau."""
    inv = investissement or {}
    ext_txt = _txt_alerte_nba(ext)
    dom_txt = _txt_alerte_nba(dom)
    pari_txt = _txt_alerte_nba(type_pari)
    marche_code = (marche or _marche_depuis_type_pari_nba(type_pari) or "").upper()
    if marche_code == "TOTAL":
        marche_txt = "Total (O/U)"
    elif marche_code == "SPREAD":
        marche_txt = "Handicap asiatique"
    else:
        marche_txt = "n/d"

    lignes = []
    if dry_run:
        lignes.append("🧪 DRY RUN — SIMULATION")
        lignes.append("")
    lignes.extend([
        "🚨 SNIPER NBA DÉCLENCHÉ 🚨",
        "",
        f"{ext_txt} @ {dom_txt}",
        f"Tip : {_tip_paris_nba(date_utc)}",
        f"Marché : {marche_txt}",
        "──────────────",
        f"🎯 ORDRE : PARIER {pari_txt}",
        f"Pinnacle : {_fmt_cote_alerte_nba(cote_pinnacle)}",
        f"True Odds : {_fmt_cote_alerte_nba(vraie_cote_pari)}",
    ])
    modele_pct = _proba_pct_alerte_nba(vraie_cote_pari)
    prise_pct = _proba_pct_alerte_nba(cote_pinnacle)
    lignes.append(f"Modèle {modele_pct} vs cote prise {prise_pct}")
    if p_novig is not None:
        try:
            lignes.append(f"Marché no-vig : {float(p_novig) * 100:.1f}%")
        except (TypeError, ValueError):
            lignes.append("Marché no-vig : n/d")

    score_ext = _fmt_nb_alerte_nba(mu_ext)
    score_dom = _fmt_nb_alerte_nba(mu_dom)
    lignes.append(f"Score projeté : {ext_txt} {score_ext} – {dom_txt} {score_dom}")

    marche_lu, cote_pari, ligne_pari = _ligne_pari_alerte_nba(type_pari, ext, dom)
    if marche_code == "TOTAL" or marche_lu == "TOTAL":
        try:
            total = float(mu_ext) + float(mu_dom)
            total_txt = f"{total:.1f}"
        except (TypeError, ValueError):
            total_txt = "n/d"
        ligne_txt = ligne_pari if ligne_pari is not None else _fmt_nb_alerte_nba(ligne_total)
        sens = cote_pari or "n/d"
        lignes.append(f"Total projeté : {total_txt} | ligne {ligne_txt} | {sens}")
    else:
        try:
            mu_e, mu_d = float(mu_ext), float(mu_dom)
            if cote_pari == str(dom):
                ecart = mu_d - mu_e
                equipe_ecart = dom_txt
            else:
                ecart = mu_e - mu_d
                equipe_ecart = ext_txt if cote_pari in (None, str(ext)) else _txt_alerte_nba(cote_pari)
            ecart_txt = f"{equipe_ecart} {ecart:+.1f}"
        except (TypeError, ValueError):
            ecart_txt = "n/d"
        if ligne_pari is not None:
            try:
                ligne_txt = f"{float(ligne_pari):+.1f}"
            except (TypeError, ValueError):
                ligne_txt = _txt_alerte_nba(ligne_pari)
        elif ligne_spread is not None:
            ligne_txt = _fmt_nb_alerte_nba(ligne_spread, signe=True)
        else:
            ligne_txt = "n/d"
        lignes.append(f"Écart projeté : {ecart_txt} | ligne {ligne_txt}")

    edge = inv.get("edge")
    edge_txt = "n/d" if edge is None else f"+{edge}%"
    lignes.append(f"🔥 Edge : {edge_txt}")
    lignes.append(
        f"B2B : {ext_txt} {_oui_non_alerte_nba(b2b_ext)} | {dom_txt} {_oui_non_alerte_nba(b2b_dom)}"
    )
    if lineups_confirmes is None:
        lineups_txt = "n/d"
    else:
        lineups_txt = "confirmés" if bool(lineups_confirmes) else "non confirmés"
    lignes.append(f"Lineups : {lineups_txt}")
    lignes.append(f"Absences : {_absences_lisibles_nba(absences)}")
    lignes.append(
        f"Impact absences : {ext_txt} {_fmt_nb_alerte_nba(impact_abs_ext, signe=True)} | "
        f"{dom_txt} {_fmt_nb_alerte_nba(impact_abs_dom, signe=True)}"
    )
    if move_pct is not None:
        try:
            lignes.append(f"Move : {float(move_pct) * 100:+.1f}%")
        except (TypeError, ValueError):
            pass

    pct = inv.get("pct_bankroll")
    if pct is None:
        mise_pct_txt = "n/d"
    else:
        try:
            pct_f = float(pct)
            if NBA_MISE_MAX_PCT > 0 and pct_f >= NBA_MISE_MAX_PCT - 1e-9:
                mise_pct_txt = f"{pct_f:.1f}% bankroll (plafond)"
            else:
                mise_pct_txt = f"{pct_f:.1f}% bankroll"
        except (TypeError, ValueError):
            mise_pct_txt = "n/d"
    mise = inv.get("mise")
    mise_txt = "n/d" if mise is None else f"{mise} €"
    lignes.extend([
        f"⚖️ Mise : {mise_pct_txt}",
        f"💵 MISE : {mise_txt}",
        "──────────────",
    ])
    if dry_run:
        lignes.append("Paper / DRY RUN — journal écrit, pas de mise réelle")
    return "\n".join(lignes)


def envoyer_alerte_nba(
    ext, dom, vraie_cote_pari, investissement, type_pari, dry_run=False, **contexte
):
    if not NBA_TELEGRAM_TOKEN or not NBA_TELEGRAM_CHAT_ID:
        log_nba("⚠️ Telegram NBA non configuré — alerte non envoyée.", level="warning")
        return
    msg = construire_message_alerte_nba(
        ext, dom, vraie_cote_pari, investissement, type_pari, dry_run=dry_run, **contexte
    )
    try:
        reponse = requests.post(
            f"https://api.telegram.org/bot{NBA_TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": NBA_TELEGRAM_CHAT_ID, "text": msg},
            timeout=10,
        )
        if reponse.status_code != 200:
            log_nba(
                f"⚠️ Telegram NBA HTTP {reponse.status_code} — alerte non confirmée.",
                level="warning",
            )
    except Exception as e:
        log_nba(f"⚠️ Erreur Telegram NBA : {e}", level="warning")


def compter_paris_en_attente_nba():
    if not os.path.exists(FICHIER_JOURNAL_NBA):
        return 0
    try:
        with open(FICHIER_JOURNAL_NBA, "r", encoding="utf-8") as f:
            return sum(1 for row in csv.DictReader(f) if row.get("Statut") == "EN ATTENTE")
    except Exception:
        return 0


def _normaliser_ligne_nba(ligne) -> float | None:
    """Normalise une ligne spread/total en float arrondi à 1 décimale."""
    try:
        return round(float(ligne), 1)
    except (TypeError, ValueError):
        return None


def _lookup_prix_ligne_nba(marche_dict, ligne_cible, side, tolerance=None):
    """Retrouve le prix d'un côté (`home`/`away`/`over`/`under`) sur une ligne.

    1. Match exact (ligne arrondie à 0.1)
    2. Sinon ligne la plus proche dans `tolerance` pts (CLV approx si la ligne
       a bougé entre prise et clôture — cas dominant du backtest).

    Retourne ``(prix: float|None, ligne_utilisee: float|None, exact: bool)``.
    """
    if not marche_dict or side is None:
        return None, None, False
    cible = _normaliser_ligne_nba(ligne_cible)
    if cible is None:
        return None, None, False
    tol = NBA_CLV_LIGNE_TOLERANCE if tolerance is None else float(tolerance)

    # Clés parfois str après JSON — normalisées en float.
    index = {}
    for k, v in marche_dict.items():
        lk = _normaliser_ligne_nba(k)
        if lk is not None and isinstance(v, dict):
            index[lk] = v

    if cible in index and side in index[cible]:
        try:
            return float(index[cible][side]), cible, True
        except (TypeError, ValueError):
            return None, None, False

    if tol <= 0 or not index:
        return None, None, False

    meilleures = sorted(index.keys(), key=lambda L: (abs(L - cible), abs(L)))
    for L in meilleures:
        if abs(L - cible) > tol + 1e-9:
            break
        if side not in index[L]:
            continue
        try:
            return float(index[L][side]), L, False
        except (TypeError, ValueError):
            continue
    return None, None, False


def _ligne_principale_nba(marche_dict, pref=None):
    """Ligne principale d'un marché spreads/totals (proche de `pref` si fourni)."""
    if not marche_dict:
        return None
    keys = []
    for k in marche_dict:
        lk = _normaliser_ligne_nba(k)
        if lk is not None:
            keys.append(lk)
    if not keys:
        return None
    if pref is not None:
        pref_n = _normaliser_ligne_nba(pref)
        if pref_n is not None:
            return min(keys, key=lambda L: (abs(L - pref_n), abs(L)))
    return sorted(keys, key=lambda L: (abs(L), L))[0]


def calculer_clv_ligne_nba(type_pari, home, away, cotes_cloture):
    """CLV « sur le numéro » (pts) : positif = meilleur numéro que la close.

    - Spread domicile (ex. ``BOS -4.5``) : ``ligne_prise - ligne_close`` (home)
      → prise -4.5 / close -5.5 = +1.0
    - Spread extérieur (ex. ``LAL +4.5``) : ``ligne_close - ligne_prise`` (home)
      → close home -5.5 / prise home -4.5 = -1.0
    - OVER : ``ligne_close - ligne_prise`` (total plus haut à la close = better over)
    - UNDER : ``ligne_prise - ligne_close``
    - ML : ``None`` (pas de ligne)

    `cotes_cloture` : dict parse Pinnacle (``spreads`` / ``totals``).
    """
    if not cotes_cloture:
        return None
    tp = str(type_pari).strip()
    tp_upper = tp.upper()

    if tp_upper.startswith("VICTOIRE"):
        return None

    if tp_upper.startswith("OVER") or tp_upper.startswith("UNDER"):
        m = re.search(r"[-+]?\d+\.?\d*", tp)
        if not m:
            return None
        ligne_prise = _normaliser_ligne_nba(m.group())
        ligne_close = _ligne_principale_nba(cotes_cloture.get("totals"), pref=ligne_prise)
        if ligne_prise is None or ligne_close is None:
            return None
        if tp_upper.startswith("OVER"):
            return round(ligne_close - ligne_prise, 1)
        return round(ligne_prise - ligne_close, 1)

    m = re.search(r"[-+]\d+\.?\d*$", tp)
    if not m:
        return None
    ligne_aff = _normaliser_ligne_nba(m.group())
    if ligne_aff is None:
        return None
    if home in tp:
        ligne_prise_home = ligne_aff
        side = "home"
    elif away in tp:
        ligne_prise_home = _normaliser_ligne_nba(-ligne_aff)
        side = "away"
    else:
        return None
    if ligne_prise_home is None:
        return None
    ligne_close_home = _ligne_principale_nba(cotes_cloture.get("spreads"), pref=ligne_prise_home)
    if ligne_close_home is None:
        return None
    if side == "home":
        return round(ligne_prise_home - ligne_close_home, 1)
    return round(ligne_close_home - ligne_prise_home, 1)


def _extraire_cote_clv_nba(home, away, type_pari, cote_actuelle, odds_cache=None, retourner_meta=False):
    """Cote Pinnacle (prise ou clôture) pour un pari — parsing du libellé `Pari`.

    Matching spread/total : ligne exacte d'abord, sinon plus proche dans
    `NBA_CLV_LIGNE_TOLERANCE`. Meta ``trouve=False`` si pas de prix résolu
    (ne pas marquer CLV_OK sur un fallback = cote actuelle).
    """
    meta = {"exact": False, "ligne_prise": None, "ligne_cloture": None, "trouve": False}
    cotes = get_odds_for_match_nba(home, away, odds_cache)
    if not cotes:
        return (cote_actuelle, meta) if retourner_meta else cote_actuelle

    tp = str(type_pari).strip()
    tp_upper = tp.upper()

    def _ok(prix, exact=True, ligne_prise=None, ligne_cloture=None):
        meta["exact"] = bool(exact)
        meta["ligne_prise"] = ligne_prise
        meta["ligne_cloture"] = ligne_cloture
        meta["trouve"] = prix is not None
        out = str(prix) if prix is not None else cote_actuelle
        return (out, meta) if retourner_meta else out

    if tp_upper.startswith("OVER") or tp_upper.startswith("UNDER"):
        m = re.search(r"[-+]?\d+\.?\d*", tp)
        if not m:
            return _ok(None)
        ligne = _normaliser_ligne_nba(m.group())
        side = "over" if tp_upper.startswith("OVER") else "under"
        prix, L, exact = _lookup_prix_ligne_nba(cotes.get("totals"), ligne, side)
        return _ok(prix, exact=exact, ligne_prise=ligne, ligne_cloture=L)

    if tp_upper.startswith("VICTOIRE"):
        # Libellé exact « Victoire TRI » (évite faux positifs substring).
        cible = tp_upper.replace("VICTOIRE", "", 1).strip()
        if cible == str(home or "").upper() and "cote_1" in cotes:
            return _ok(cotes["cote_1"], exact=True)
        if cible == str(away or "").upper() and "cote_2" in cotes:
            return _ok(cotes["cote_2"], exact=True)
        return _ok(None)

    m = re.search(r"[-+]\d+\.?\d*$", tp)
    if not m:
        return _ok(None)
    ligne_affichee = _normaliser_ligne_nba(m.group())
    if ligne_affichee is None:
        return _ok(None)

    # Convention cotes : spreads indexés par ligne domicile.
    # Pari domicile « BOS -4.5 » → clé -4.5 side home.
    # Pari extérieur « LAL +4.5 » → clé domicile -4.5 side away.
    if home in tp:
        cle_dom = ligne_affichee
        side = "home"
    elif away in tp:
        cle_dom = _normaliser_ligne_nba(-ligne_affichee)
        side = "away"
    else:
        return _ok(None)

    prix, L, exact = _lookup_prix_ligne_nba(cotes.get("spreads"), cle_dom, side)
    return _ok(prix, exact=exact, ligne_prise=cle_dom, ligne_cloture=L)


def _cote_clv_plausible_nba(cote_prise, cote_clv, max_dev_rel=None, type_pari=None):
    """Rejette les cotes live blowout (ex. ML 3.01 → 1.25) qui ne sont pas une close pré-tip.

    ML : seuil dédié ``NBA_CLV_MAX_DEV_REL_ML`` (plus strict) — pattern NHL + garde steam.
    """
    if max_dev_rel is None:
        tp = str(type_pari or "").strip().upper()
        max_dev = NBA_CLV_MAX_DEV_REL_ML if tp.startswith("VICTOIRE") else NBA_CLV_MAX_DEV_REL
    else:
        max_dev = float(max_dev_rel)
    try:
        prise = float(cote_prise)
        clv = float(cote_clv)
    except (TypeError, ValueError):
        return False
    if prise <= 1.0 or clv <= 1.0:
        return False
    return abs(clv - prise) / prise <= max_dev


def _ml_coherent_avec_spread_nba(cotes, type_pari, home, away) -> bool:
    """True si favori ML et favori spread du même snapshot Pinnacle sont alignés.

    Ex. PHI ML 1.76 (favori) + ligne principale CLE −4.5 (PHI outsider) → incohérent
    (souvent cote live / mauvaise close). Spread/total : toujours True.
    """
    if not NBA_CLV_COHERENCE_ML_SPREAD or not cotes:
        return True
    tp = str(type_pari or "").strip().upper()
    if not tp.startswith("VICTOIRE"):
        return True
    try:
        c1, c2 = float(cotes["cote_1"]), float(cotes["cote_2"])
    except (KeyError, TypeError, ValueError):
        return True
    main = _ligne_principale_nba(cotes.get("spreads"))
    if main is None:
        return True
    # Match serré : skip (juice peut croiser ML ≈ even et spread ±1.5)
    if abs(main) < 1.5 and abs(c1 - c2) / min(c1, c2) < 0.08:
        return True
    home_ml_fav = c1 < c2
    home_spread_fav = main < 0
    return home_ml_fav == home_spread_fav


def _normaliser_etat_scoreboard_nba(game_status=None, statut_texte=None) -> str | None:
    """Mappe cdn.nba.com → PRE / LIVE / OFF (miroir NHL gameState)."""
    try:
        gs = int(game_status) if game_status is not None else None
    except (TypeError, ValueError):
        gs = None
    if gs == 1:
        return "PRE"
    if gs == 2:
        return "LIVE"
    if gs == 3:
        return "OFF"
    txt = str(statut_texte or "").strip().lower()
    if not txt:
        return None
    if any(k in txt for k in ("final", "end", "terminé", "termine")):
        return "OFF"
    if any(k in txt for k in ("progress", "q1", "q2", "q3", "q4", "ot", "half", "live")):
        return "LIVE"
    if any(k in txt for k in ("schedul", "pregame", "pre-game", "not start", "tip")):
        return "PRE"
    return None


def _etat_depuis_espn_nba(home, away, date_utc=None) -> str | None:
    """État match via ESPN (repli PA si cdn.nba.com down)."""
    ev = _trouver_event_espn(home, away, date_utc=date_utc)
    if not ev:
        return None
    typ = ((ev.get("status") or {}).get("type") or {})
    name = str(typ.get("name") or "").upper()
    state = str(typ.get("state") or "").lower()
    if typ.get("completed") or state == "post" or "FINAL" in name:
        return "OFF"
    if state == "in" or any(k in name for k in ("IN_PROGRESS", "HALFTIME", "PERIOD", "OVERTIME")):
        return "LIVE"
    if state == "pre" or any(k in name for k in ("SCHEDULED", "PREGAME", "DELAYED")):
        return "PRE"
    return None


def _index_etats_scoreboard_nba(scoreboard=None) -> dict:
    """Index (game_id → état) et ((dom, ext) → état) pour un cycle CLV."""
    jeux = scoreboard if scoreboard is not None else fetch_live_scoreboard()
    by_id, by_teams = {}, {}
    for m in jeux or []:
        etat = _normaliser_etat_scoreboard_nba(m.get("game_status"), m.get("statut"))
        if not etat:
            continue
        gid = str(m.get("game_id") or "").strip()
        if gid:
            by_id[gid] = etat
        dom, ext = m.get("domicile"), m.get("exterieur")
        if dom and ext:
            by_teams[(dom, ext)] = etat
    return {"by_id": by_id, "by_teams": by_teams}


def _etat_match_nba(game_id=None, home=None, away=None, date_utc=None, etats_index=None) -> str | None:
    """État match PRE/LIVE/OFF — miroir ``_etat_match_nhl`` (FUT/PRE vs LIVE/OFF).

    1. Scoreboard cdn.nba.com (index cycle)
    2. ESPN scoreboard
    """
    gid = str(game_id or "").split("|")[0].strip()
    idx = etats_index or {}
    by_id, by_teams = idx.get("by_id") or {}, idx.get("by_teams") or {}
    if gid and gid in by_id:
        return by_id[gid]
    if home and away and (home, away) in by_teams:
        return by_teams[(home, away)]
    if home and away:
        return _etat_depuis_espn_nba(home, away, date_utc=date_utc)
    return None


def _tip_utc_match_nba(home, away, odds_cache=None):
    """Tip-off UTC depuis Odds cache (commence_time) — jamais la Date journal."""
    cotes = get_odds_for_match_nba(home, away, odds_cache) if home and away else None
    tip_raw = (cotes or {}).get("commence_time") or (cotes or {}).get("date_utc")
    return _parse_utc_nba(tip_raw) if tip_raw else None


def _match_deja_tippe_nba(home, away, odds_cache=None, maintenant=None, tip_utc=None):
    """True si tip-off déjà passé (horloge) — repli si état scoreboard inconnu."""
    maintenant = maintenant or datetime.now(timezone.utc)
    tip = tip_utc or _tip_utc_match_nba(home, away, odds_cache)
    return tip is not None and maintenant >= tip


def _match_clv_fige_nba(
    home, away, game_id=None, odds_cache=None, maintenant=None,
    tip_utc=None, etats_index=None,
) -> bool:
    """True → ne plus mettre à jour Cote_CLV (match commencé / fini).

    Priorité NHL : état officiel ; horloge tip réelle en secours (pas Date prise).
    Sans tip ni état → False (on continue à tracker).
    """
    tip_iso = tip_utc.isoformat() if isinstance(tip_utc, datetime) else tip_utc
    etat = _etat_match_nba(
        game_id=game_id, home=home, away=away, date_utc=tip_iso, etats_index=etats_index,
    )
    if etat:
        return etat not in ETATS_MATCH_CLV_NBA
    return _match_deja_tippe_nba(
        home, away, odds_cache=odds_cache, maintenant=maintenant, tip_utc=tip_utc,
    )


def _clv_non_trackee(row_or_prise, cote_clv=None) -> bool:
    """True si close jamais capturée (CLV_OK≠OUI et prise≈clv)."""
    if isinstance(row_or_prise, dict):
        row = row_or_prise
        if str(row.get("CLV_OK") or "").strip().upper() == "OUI":
            return False
        cote_prise, cote_clv = row.get("Cote_Prise"), row.get("Cote_CLV")
    else:
        cote_prise = row_or_prise
    try:
        return abs(float(cote_prise) - float(cote_clv)) < 1e-9
    except (TypeError, ValueError):
        return True


def _tip_utc_depuis_schedule_nba(home, away, game_id=None, date_hint=None):
    """Tip exact via cache schedule (slug YYYYMMDD_AWAY_HOME ou date hint)."""
    jour = None
    gid = str(game_id or "").split("|")[0]
    m_slug = re.match(r"^(\d{8})_", gid)
    if m_slug:
        jour = m_slug.group(1)
    elif date_hint:
        tip_h = _parse_utc_nba(date_hint)
        if tip_h:
            jour = tip_h.strftime("%Y%m%d")
    # Essayer saison courante + précédente (présaison à cheval)
    for season_year in (NBA_SEASON, NBA_SEASON - 1, NBA_SEASON + 1):
        for m in _lire_schedule_disque_nba(season_year) or []:
            if m.get("domicile") != home or m.get("exterieur") != away:
                continue
            tip = _parse_utc_nba(m.get("date_utc"))
            if tip is None:
                continue
            if jour and tip.strftime("%Y%m%d") != jour:
                continue
            return tip
    return None


def _tip_candidats_depuis_slug_nba(game_id, date_hint=None):
    """Heuristique tip UTC pour présaison (hors schedule régulière).

    Les tip-offs NBA US tombent souvent entre 16h et 04h UTC le jour du slug.
    """
    jour = None
    m_slug = re.match(r"^(\d{8})_", str(game_id or ""))
    if m_slug:
        jour = m_slug.group(1)
    elif date_hint:
        tip_h = _parse_utc_nba(date_hint)
        if tip_h:
            jour = tip_h.strftime("%Y%m%d")
    if not jour:
        return []
    try:
        base = datetime.strptime(jour, "%Y%m%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return []
    out = []
    for h, day_off in (
        (16, 0), (17, 0), (19, 0), (20, 0), (23, 0),
        (0, 1), (1, 1), (2, 1), (3, 1), (4, 1),
    ):
        out.append(base + timedelta(days=day_off, hours=h))
    return out


def _tip_utc_pour_row_nba(row, odds_cache=None):
    """Meilleure estimation tip : odds → schedule → ESPN → heuristique slug.

    ``Date`` journal = heure de prise — utilisée seulement comme jour calendaire
    (filtre schedule / ESPN), jamais comme tip-off.
    """
    dom, ext = row.get("Domicile"), row.get("Exterieur")
    tip = _tip_utc_match_nba(dom, ext, odds_cache)
    if tip:
        return tip
    tip = _tip_utc_depuis_schedule_nba(
        dom, ext, game_id=row.get("ID_Match"), date_hint=row.get("Date"),
    )
    if tip:
        return tip
    try:
        ev = _trouver_event_espn(dom, ext, date_utc=row.get("Date"))
        if ev:
            tip = _parse_utc_nba(ev.get("date"))
            if tip:
                return tip
    except Exception:
        pass
    # Heuristique slug : ne pas prendre cands[0] aveuglément — seulement si slug YYYYMMDD_
    gid = str(row.get("ID_Match") or "")
    if re.match(r"^\d{8}_", gid):
        cands = _tip_candidats_depuis_slug_nba(gid, row.get("Date"))
        return cands[0] if cands else None
    return None


def _fetch_cotes_historiques_tip_nba(home, away, tip_utc, tip_alternatifs=None):
    """Snapshot Pinnacle historique à tip−N min (Odds API /v4/historical/).

    Si ``tip_utc`` rate (présaison), essaie ``tip_alternatifs`` (fenêtres horaires).
    """
    if not NBA_CLV_HISTORIQUE_ACTIF or not ODDS_API_KEY:
        return None
    tips = []
    for t in [tip_utc, *(tip_alternatifs or [])]:
        if t is not None and t not in tips:
            tips.append(t)
    if not tips:
        return None
    sports = ["basketball_nba"]
    if NBA_ODDS_INCLUDE_PRESEASON:
        sports.append("basketball_nba_preseason")
    for tip in tips:
        instant = tip - timedelta(minutes=max(NBA_CLV_HISTORIQUE_MINUTES, 1.0))
        date_str = instant.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for sport in sports:
            try:
                r = requests.get(
                    f"https://api.the-odds-api.com/v4/historical/sports/{sport}/odds",
                    params={
                        "apiKey": ODDS_API_KEY,
                        "regions": "eu",
                        "markets": "h2h,spreads,totals",
                        "bookmakers": "pinnacle",
                        "oddsFormat": "decimal",
                        "date": date_str,
                    },
                    timeout=25,
                )
                _traiter_quota_odds_api_nba(r)
                if r.status_code != 200:
                    continue
                payload = r.json() or {}
                data = payload.get("data", payload) if isinstance(payload, dict) else payload
                if not isinstance(data, list):
                    continue
                for game in data:
                    parsed = _parse_pinnacle_game_nba(game)
                    if parsed and parsed.get("home") == home and parsed.get("away") == away:
                        return parsed
            except Exception as e:
                log_nba(f"⚠️ CLV historique {sport} {away}@{home} : {e}", level="warning")
    return None


def _appliquer_cloture_historique_nba(row, odds_hist=None, tip_utc=None):
    """Secours uniquement : remplit Cote_CLV si jamais tracké en pré-tip (modèle NHL).

    N'écrase pas une close live déjà capturée (``CLV_OK=OUI`` / prise≠clv).
    """
    if not _clv_non_trackee(row):
        return False
    dom, ext, typ = row.get("Domicile"), row.get("Exterieur"), row.get("Pari")
    if odds_hist is None:
        tip = tip_utc or _tip_utc_pour_row_nba(row)
        if tip is None:
            return False
        odds_hist = _fetch_cotes_historiques_tip_nba(dom, ext, tip)
    if not odds_hist:
        return False
    if not _ml_coherent_avec_spread_nba(odds_hist, typ, dom, ext):
        log_nba(
            f"⚠️ CLV historique incohérent ML↔spread {ext}@{dom} {typ} — ignoré",
            level="warning",
        )
        return False
    cache = {(dom, ext): odds_hist}
    nv, meta = _extraire_cote_clv_nba(dom, ext, typ, row.get("Cote_CLV"), cache, retourner_meta=True)
    if not meta.get("trouve"):
        return False
    try:
        nv_f = float(nv)
    except (TypeError, ValueError):
        return False
    if not _cote_clv_plausible_nba(row.get("Cote_Prise"), nv_f, max_dev_rel=0.85, type_pari=typ):
        log_nba(
            f"⚠️ CLV historique écart extrême {ext}@{dom} {typ} : "
            f"prise {row.get('Cote_Prise')} → {nv}",
            level="warning",
        )
        return False
    row["Cote_CLV"] = str(nv)
    row["CLV_OK"] = "OUI"
    return True


def _backfill_clv_historique_nba(max_matchs=40):
    """Rattrape les paris déjà joués sans close (CLV_OK vide / prise=clv)."""
    if not NBA_CLV_HISTORIQUE_ACTIF:
        return
    rows = _lire_journal_nba()
    if not rows:
        return
    hist_cache: dict[tuple, dict | None] = {}
    n_ok, n_try = 0, 0
    for row in rows:
        if not _clv_non_trackee(row):
            continue
        dom, ext = row.get("Domicile"), row.get("Exterieur")
        cle = (dom, ext, str(row.get("ID_Match") or "").split("|")[0][:8])
        n_try += 1
        if cle not in hist_cache:
            if len(hist_cache) >= max_matchs:
                hist_cache[cle] = None
            else:
                tip = _tip_utc_pour_row_nba(row)
                alts = _tip_candidats_depuis_slug_nba(row.get("ID_Match"), row.get("Date"))
                hist_cache[cle] = _fetch_cotes_historiques_tip_nba(
                    dom, ext, tip, tip_alternatifs=alts,
                )
                if hist_cache[cle]:
                    log_nba(f"📥 Close historique {ext}@{dom} tip≈{tip}")
        if _appliquer_cloture_historique_nba(row, odds_hist=hist_cache.get(cle)):
            n_ok += 1
    if n_ok:
        _ecrire_journal_nba(rows)
        log_nba(f"📊 Backfill CLV historique — {n_ok}/{n_try} ligne(s) mises à jour")
    elif n_try:
        log_nba(
            f"ℹ️ Backfill CLV — 0/{n_try} (tip schedule manquant ou Odds historique vide)",
            level="warning",
        )


def _reparer_clv_aberrants_nba(odds_cache=None, etats_index=None):
    """Reset Cote_CLV aberrante uniquement si match déjà figé (LIVE/OFF / tip passé).

    Évite d'effacer un vrai steam pré-tip > seuil ML (ex. 22 %).
    """
    rows = _lire_journal_nba()
    if not rows:
        return
    etats_index = etats_index or _index_etats_scoreboard_nba()
    maintenant = datetime.now(timezone.utc)
    n = 0
    for row in rows:
        prise, clv, typ = row.get("Cote_Prise"), row.get("Cote_CLV"), row.get("Pari")
        if not (prise and clv) or _cote_clv_plausible_nba(prise, clv, type_pari=typ):
            continue
        tip = _tip_utc_pour_row_nba(row, odds_cache)
        if not _match_clv_fige_nba(
            row.get("Domicile"), row.get("Exterieur"),
            game_id=str(row.get("ID_Match") or "").split("|")[0],
            odds_cache=odds_cache, maintenant=maintenant, tip_utc=tip,
            etats_index=etats_index,
        ):
            continue
        row["Cote_CLV"], row["CLV_OK"] = prise, "NON"
        n += 1
    if n:
        _ecrire_journal_nba(rows)
        log_nba(
            f"🛠️ CLV réparé — {n} ligne(s) aberrante(s) post-tip "
            f"(ML≤{NBA_CLV_MAX_DEV_REL_ML:.0%}) → reset à Cote_Prise"
        )


def traquer_et_actualiser_clv_nba(odds_cache=None, etats_index=None):
    """Met à jour Cote_CLV uniquement en pré-match (PRE) — modèle NHL."""
    rows = _lire_journal_nba()
    if not rows:
        return
    odds_cache = odds_cache if odds_cache is not None else fetch_all_pinnacle_odds_nba()
    etats_index = etats_index if etats_index is not None else _index_etats_scoreboard_nba()
    maj = False
    n_upd = n_fige = n_miss = n_skip_plaus = n_skip_coh = 0
    maintenant = datetime.now(timezone.utc)
    for row in rows:
        if row.get("Statut") != "EN ATTENTE":
            continue
        dom, ext, type_pari = row.get("Domicile"), row.get("Exterieur"), row.get("Pari")
        tip = _tip_utc_pour_row_nba(row, odds_cache)
        if _match_clv_fige_nba(
            dom, ext, game_id=str(row.get("ID_Match") or "").split("|")[0],
            odds_cache=odds_cache, maintenant=maintenant, tip_utc=tip,
            etats_index=etats_index,
        ):
            n_fige += 1
            continue
        cotes = get_odds_for_match_nba(dom, ext, odds_cache)
        if not cotes:
            n_miss += 1
            continue
        nv_cote, meta = _extraire_cote_clv_nba(
            dom, ext, type_pari, row.get("Cote_CLV"), odds_cache, retourner_meta=True,
        )
        if not meta.get("trouve"):
            n_miss += 1
            continue
        plausible = _cote_clv_plausible_nba(row.get("Cote_Prise"), nv_cote, type_pari=type_pari)
        coherent = _ml_coherent_avec_spread_nba(cotes, type_pari, dom, ext)
        if not coherent:
            if nv_cote != row.get("Cote_CLV"):
                n_skip_coh += 1
                log_nba(
                    f"⚠️ CLV ignoré (ML↔spread incohérent) {ext}@{dom} {type_pari} : "
                    f"prise {row.get('Cote_Prise')} → {nv_cote}",
                    level="warning",
                )
            continue
        if nv_cote != row.get("Cote_CLV"):
            if not plausible:
                n_skip_plaus += 1
                log_nba(
                    f"⚠️ CLV ignoré (écart trop fort) {ext}@{dom} {type_pari} : "
                    f"prise {row.get('Cote_Prise')} → {nv_cote}",
                    level="warning",
                )
                continue
            row["Cote_CLV"] = nv_cote
        elif str(row.get("CLV_OK") or "").upper() == "OUI":
            continue
        row["CLV_OK"] = "OUI"
        maj = True
        n_upd += 1
    if maj:
        _ecrire_journal_nba(rows)
    if n_upd or n_fige or n_miss or n_skip_plaus or n_skip_coh:
        log_nba(
            f"📈 CLV cycle — maj={n_upd} | figé={n_fige} | miss={n_miss} | "
            f"écart rejeté={n_skip_plaus} | incohérent={n_skip_coh}"
        )


def calculer_bankroll_dynamique_nba(capital_de_base=None):
    capital_de_base = NBA_BANKROLL if capital_de_base is None else capital_de_base
    if not os.path.exists(FICHIER_JOURNAL_NBA):
        return capital_de_base
    profit_total = 0.0
    try:
        with open(FICHIER_JOURNAL_NBA, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Statut") in ("GAGNÉ", "PERDU"):
                    profit_total += float(row["P&L"])
        return round(max(capital_de_base + profit_total, 10.0), 2)
    except Exception as e:
        log_nba(f"⚠️ Erreur calcul bankroll NBA : {e}", level="warning")
        return capital_de_base


def _est_nba_game_id(game_id):
    """True si ``game_id`` ressemble à un id stats.nba.com (régulière ``002…`` ou présaison ``001…``)."""
    s = str(game_id or "").strip()
    return (
        len(s) >= 8
        and s.isdigit()
        and (s.startswith(GAME_ID_PREFIX_REGULAR) or s.startswith(GAME_ID_PREFIX_PRESEASON))
    )


def _slug_match_stable_nba(home, away, date_utc):
    """Id journal stable indépendant de la source (live / Odds / schedule)."""
    tip = _parse_utc_nba(date_utc)
    jour = tip.strftime("%Y%m%d") if tip else "nodate"
    return f"{jour}_{away}_{home}"


def _lire_schedule_disque_nba(season_year=None):
    """Lit le calendrier depuis le cache disque uniquement (pas d'appel nba_api).

    Sur PA, stats.nba.com timeout : on ne doit pas bloquer le scan Odds pour
    résoudre un game_id — le slug stable suffit en secours.
    """
    season_year = season_year or NBA_SEASON
    season_str = _nba_season_str(season_year)
    chemin = os.path.join(NBA_DATA_DIR, f"schedule_{season_str}.json")
    cache = _lire_cache_disque(chemin)
    return cache if isinstance(cache, list) else []


def _as_utc_nba(dt):
    """Force un ``datetime`` en aware UTC (secours si une source renvoie du naive)."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _lookup_nba_game_id_schedule(home, away, date_utc=None):
    """Retrouve le ``game_id`` NBA via le calendrier en cache disque (pas de réseau)."""
    if not home or not away:
        return None
    tip = _as_utc_nba(_parse_utc_nba(date_utc)) if date_utc else None
    schedule = _lire_schedule_disque_nba(NBA_SEASON)
    best, best_dt = None, None
    for m in schedule or []:
        if m.get("domicile") != home or m.get("exterieur") != away:
            continue
        gid = m.get("game_id")
        if not _est_nba_game_id(gid):
            continue
        if tip is None:
            return str(gid)
        mt = _as_utc_nba(_parse_utc_nba(m.get("date_utc")))
        if mt is None:
            continue
        try:
            delta = abs((mt - tip).total_seconds())
        except TypeError:
            continue
        if delta <= 36 * 3600 and (best_dt is None or delta < best_dt):
            best, best_dt = str(gid), delta
    return best


def _normaliser_game_id_match_nba(home, away, date_utc=None, candidate_id=None):
    """Id stable pour journal / dédup : NBA id si possible, sinon slug date+équipes.

    Évite les Odds ``event_id`` (cassent le règlement boxscore) et les
    bascules live↔Odds qui dupliqueraient les paris paper.
    """
    if _est_nba_game_id(candidate_id):
        return str(candidate_id).strip()
    gid = _lookup_nba_game_id_schedule(home, away, date_utc=date_utc)
    if gid:
        return gid
    return _slug_match_stable_nba(home, away, date_utc)


def _score_final_depuis_espn(home, away, date_utc=None):
    """Repli règlement PA : score final ESPN si cdn.nba.com / game_id absents."""
    ev = _trouver_event_espn(home, away, date_utc=date_utc)
    if not ev:
        return None
    status = ((ev.get("status") or {}).get("type") or {})
    completed = bool(status.get("completed")) or str(status.get("name", "")).upper() in (
        "STATUS_FINAL", "STATUS_FULL_TIME",
    )
    if not completed and "final" not in str(status.get("description", "")).lower():
        return None
    comps = ((ev.get("competitions") or [{}])[0].get("competitors")) or []
    score_home = score_away = None
    for c in comps:
        tri = _espn_abbrev_to_nba((c.get("team") or {}).get("abbreviation"))
        try:
            sc = int(float(c.get("score")))
        except (TypeError, ValueError):
            continue
        if tri == home:
            score_home = sc
        elif tri == away:
            score_away = sc
    if score_home is None or score_away is None:
        return None
    return score_away, score_home


def get_match_result_nba(game_id, home=None, away=None, date_utc=None):
    """Score final `(score_away, score_home)` si le match est terminé.

    1. Boxscore live cdn.nba.com si ``game_id`` NBA valide (ou résolu via schedule)
    2. Scoreboard ESPN (repli PA — cdn souvent down)
    """
    gid = str(game_id or "").strip()
    if not _est_nba_game_id(gid) and home and away:
        gid = _lookup_nba_game_id_schedule(home, away, date_utc=date_utc) or gid

    if _est_nba_game_id(gid):
        try:
            from nba_api.live.nba.endpoints import boxscore as live_boxscore
            r = live_boxscore.BoxScore(game_id=str(gid), timeout=15)
            d = r.get_dict()
            game = d.get("game", {})
            if game.get("gameStatus") == 3:
                h = game.get("homeTeam", {})
                a = game.get("awayTeam", {})
                return int(a.get("score", 0)), int(h.get("score", 0))
        except Exception:
            pass

    if home and away:
        return _score_final_depuis_espn(home, away, date_utc=date_utc)
    return None


def regler_pari_nba(pari, home, away, score_home, score_away):
    """Règle un pari (libellé `Pari`) → ``(gagne, push)`` — parité backtest."""
    pari_s, pari_u = str(pari), str(pari).upper()
    if pari_u.startswith("VICTOIRE"):
        cible = pari_u.replace("VICTOIRE", "", 1).strip()
        if cible == str(home or "").upper():
            return score_home > score_away, False
        if cible == str(away or "").upper():
            return score_away > score_home, False
        return False, False

    if pari_u.startswith("OVER") or pari_u.startswith("UNDER"):
        m = re.search(r"[-+]?\d+\.?\d*", pari_s)
        if not m:
            return False, False
        cut, total_pts = float(m.group()), score_home + score_away
        if total_pts == cut:
            return False, True
        return (total_pts > cut, False) if pari_u.startswith("OVER") else (total_pts < cut, False)

    m = re.search(r"[-+]\d+\.?\d*$", pari_s)
    if not m:
        return False, False
    ligne = float(m.group())
    if str(home) in pari_s:
        marge = score_home - score_away
    elif str(away) in pari_s:
        marge = score_away - score_home
    else:
        return False, False
    couverture = marge + ligne
    if couverture == 0:
        return False, True
    return couverture > 0, False


def lancer_la_balayeuse_nba():
    """Règle les paris `EN ATTENTE` terminés (ML/SPREAD/TOTAL + push) — pattern NHL."""
    rows = _lire_journal_nba()
    if not rows:
        return
    hist_cache: dict[tuple, dict | None] = {}
    modifie, n_clv_hist = False, 0
    for row in rows:
        if row.get("Statut") != "EN ATTENTE":
            continue
        game_id = str(row["ID_Match"]).split("|")[0]
        ext, dom = row.get("Exterieur"), row.get("Domicile")
        tip = _tip_utc_pour_row_nba(row)
        tip_iso = tip.isoformat() if tip else row.get("Date")
        try:
            res = get_match_result_nba(game_id, home=dom, away=ext, date_utc=tip_iso)
        except Exception as e:
            log_nba(
                f"⚠️ Balayeuse NBA {ext}@{dom} ({game_id}) : {type(e).__name__}: {e}",
                level="warning",
            )
            continue
        if not res:
            continue
        if _clv_non_trackee(row):
            cle_h = (dom, ext, str(game_id)[:8])
            if cle_h not in hist_cache:
                alts = _tip_candidats_depuis_slug_nba(game_id, tip_iso)
                hist_cache[cle_h] = _fetch_cotes_historiques_tip_nba(
                    dom, ext, tip, tip_alternatifs=alts,
                )
            if _appliquer_cloture_historique_nba(row, odds_hist=hist_cache.get(cle_h)):
                n_clv_hist += 1
        score_ext, score_dom = res
        mise, cote_book = float(row["Mise_€"]), float(row["Cote_Prise"])
        gagne, push = regler_pari_nba(row["Pari"], dom, ext, score_dom, score_ext)
        if push:
            row["Statut"], row["P&L"] = "PUSH", "0.00"
        else:
            row["Statut"] = "GAGNÉ" if gagne else "PERDU"
            row["P&L"] = f"{round(mise * (cote_book - 1), 2) if gagne else -mise}"
        modifie = True
    if modifie:
        _ecrire_journal_nba(rows)
        if n_clv_hist:
            log_nba(f"📊 CLV historique appliqué au règlement — {n_clv_hist} ligne(s)")


def _parse_utc_nba(date_str):
    """Parse une date en ``datetime`` **toujours aware UTC**.

    Le journal écrit ``YYYY-MM-DD HH:MM`` (naive) ; le schedule/Odds utilisent
    ISO avec ``Z``. Sans normalisation → TypeError naive vs aware (balayeuse PA).
    """
    if not date_str:
        return None
    try:
        s = str(date_str).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        # Journal / formats locaux : espace → T pour fromisoformat
        if " " in s and "T" not in s:
            s = s.replace(" ", "T", 1)
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _filtrer_matchs_fenetre_scan(matchs, maintenant=None):
    """Garde les matchs PRE dans ``NBA_SCAN_HEURES_AVANCE`` (pas de paris post-tip)."""
    maintenant = maintenant or datetime.now(timezone.utc)
    eligibles = []
    for m in matchs or []:
        if not m.get("domicile") or not m.get("exterieur"):
            continue
        etat = _normaliser_etat_scoreboard_nba(m.get("game_status"), m.get("statut"))
        if etat in ("LIVE", "OFF"):
            continue
        date_utc = _parse_utc_nba(m.get("date_utc"))
        if date_utc:
            if maintenant >= date_utc:
                continue  # tip passé — plus de nouveaux paris
            if (date_utc - maintenant).total_seconds() / 3600.0 > NBA_SCAN_HEURES_AVANCE:
                continue
        eligibles.append(m)
    return eligibles


def _matchs_depuis_schedule_fenetre(maintenant=None):
    """Repli ScheduleLeagueV2 quand le live scoreboard cdn.nba.com est vide."""
    maintenant = maintenant or datetime.now(timezone.utc)
    try:
        schedule = fetch_saison_schedule(season_year=NBA_SEASON)
    except Exception as e:
        log_nba(f"⚠️ schedule fallback scan : {type(e).__name__}: {e}", level="warning")
        return []
    return _filtrer_matchs_fenetre_scan(schedule, maintenant=maintenant)


def _matchs_depuis_odds_cache(odds_cache, maintenant=None):
    """Repli Odds API (Pinnacle) — indispensable sur PythonAnywhere où
    stats.nba.com / cdn.nba.com timeout souvent alors que The Odds API répond.

    ``game_id`` = id NBA (schedule) ou slug stable date+équipes — jamais l'event_id
    Odds brut (casse le règlement boxscore et peut dupliquer vs live).
    """
    maintenant = maintenant or datetime.now(timezone.utc)
    bruts = []
    for (home, away), parsed in (odds_cache or {}).items():
        commence = parsed.get("commence_time") or parsed.get("date_utc")
        bruts.append({
            "game_id": _normaliser_game_id_match_nba(home, away, commence),
            "date_utc": commence,
            "statut": "",
            "domicile": home,
            "exterieur": away,
        })
    return _filtrer_matchs_fenetre_scan(bruts, maintenant=maintenant)


def get_nba_games_today(odds_cache=None):
    """Programme à scanner, par ordre de préférence :
    1. live scoreboard cdn.nba.com
    2. événements Odds API déjà fetchés (rapide — prioritaire sur PA où
       stats.nba.com timeout)
    3. calendrier ScheduleLeagueV2 (cache disque / nba_api — peut être lent)
    """
    maintenant = datetime.now(timezone.utc)
    matchs = _filtrer_matchs_fenetre_scan(fetch_live_scoreboard(), maintenant=maintenant)
    if matchs:
        return matchs
    odds_m = _matchs_depuis_odds_cache(odds_cache, maintenant=maintenant)
    if odds_m:
        log_nba(
            f"ℹ️ live scoreboard vide — repli Odds API : {len(odds_m)} match(s) "
            f"dans la fenêtre {NBA_SCAN_HEURES_AVANCE:g}h"
        )
        return odds_m
    if odds_cache:
        tips = []
        for parsed in odds_cache.values():
            t = _parse_utc_nba(parsed.get("commence_time") or parsed.get("date_utc"))
            if t:
                tips.append(t)
        if tips:
            nxt = min(tips)
            heures = (nxt - maintenant).total_seconds() / 3600.0
            log_nba(
                f"ℹ️ Odds API : {len(odds_cache)} match(s) indexés, 0 dans la fenêtre "
                f"{NBA_SCAN_HEURES_AVANCE:g}h — prochain tip dans {heures:.0f} h "
                f"({nxt.strftime('%Y-%m-%d %H:%MZ')})"
            )
    repli = _matchs_depuis_schedule_fenetre(maintenant=maintenant)
    if repli:
        log_nba(
            f"ℹ️ live+odds vides — repli schedule : {len(repli)} match(s) "
            f"dans la fenêtre {NBA_SCAN_HEURES_AVANCE:g}h"
        )
    return repli


def _executer_opportunite_nba(opp):
    """Envoie Telegram + journal pour une opportunité déjà réservée (marché claimé)."""
    home, away = opp["home"], opp["away"]
    best = opp["best_pari"]
    log_nba(
        f"🎯 Edge {best['inv']['edge']}% [{best.get('marche', '?')}] — "
        f"{best['type']} ({away} @ {home}) mise {best['inv']['mise']} €"
        + (" [DRY RUN]" if NBA_DRY_RUN else "")
    )
    envoyer_alerte_nba(
        away, home, best["cote_vraie"], best["inv"], best["type"], dry_run=NBA_DRY_RUN,
        cote_pinnacle=best.get("cote_book"),
        marche=best.get("marche"),
        date_utc=opp.get("date_utc"),
        mu_ext=opp.get("mu_away"), mu_dom=opp.get("mu_home"),
        b2b_ext=opp.get("away_b2b"), b2b_dom=opp.get("home_b2b"),
        lineups_confirmes=opp.get("lineups_confirmes"),
        absences=opp.get("absences_detail", ""),
        impact_abs_ext=opp.get("impact_abs_away"),
        impact_abs_dom=opp.get("impact_abs_home"),
        ligne_spread=opp.get("ligne_spread"),
        ligne_total=opp.get("ligne_total"),
        move_pct=opp.get("move_pct"),
    )
    skips_marquer_pris(FICHIER_SKIPS_NBA, "NBA", str(opp.get("id_match") or "").split("|")[0], best["type"])
    enregistrer_transaction_nba(
        opp["id_match"], away, home, best["type"], best["cote_vraie"], best["inv"], best["cote_book"],
        mu_ext=opp.get("mu_away"), mu_dom=opp.get("mu_home"),
        b2b_ext=bool(opp.get("away_b2b", False)), b2b_dom=bool(opp.get("home_b2b", False)),
        lineups_confirmes=opp.get("lineups_confirmes", True),
        impact_abs_ext=opp.get("impact_abs_away", 0.0),
        impact_abs_dom=opp.get("impact_abs_home", 0.0),
        absences=opp.get("absences_detail", ""),
        mu_ext_raw=opp.get("mu_away_raw"), mu_dom_raw=opp.get("mu_home_raw"),
        ligne_spread=opp.get("ligne_spread"), ligne_total=opp.get("ligne_total"),
        move_pct=opp.get("move_pct"),
    )


def _edge_pct_nba(prob, cote):
    try:
        p, c = float(prob), float(cote)
    except (TypeError, ValueError):
        return None
    if c <= 1.0 or p <= 0:
        return None
    return (p - 1.0 / c) * 100.0


def _journaliser_ecartes_nba(m, probas, cotes_match, retenus_types, raison, candidat_types=None):
    """Log les sélections non prises. N'influence pas la décision."""
    if not skips_actif("NBA"):
        return
    home, away = m.get("home"), m.get("away")
    gid = str(m.get("game_id") or "")
    kick = m.get("date_utc") or ""
    emin = skips_edge_min_pct("NBA")
    retenus = set(retenus_types or [])
    candidats = set(candidat_types or [])

    def _log(marche, pari, prob, cote):
        if pari in retenus:
            return
        raison_ligne = raison
        if raison != "LINEUPS":
            raison_ligne = "SELECTION" if pari in candidats else "EDGE_SOUS_SEUIL"
        edge = _edge_pct_nba(prob, cote)
        if edge is None:
            return
        enregistrer_skip(
            FICHIER_SKIPS_NBA,
            sport="NBA",
            id_match=gid,
            pari=pari,
            raison=raison_ligne,
            cote_ref=cote,
            edge_pct=edge,
            kickoff=kick,
            exterieur=away,
            domicile=home,
            marche=marche,
            vraie_cote=(1.0 / prob) if prob else None,
            edge_min_pct=emin,
        )

    if "SPREAD" in NBA_MARCHES_ACTIFS:
        for ligne, prix in (cotes_match.get("spreads") or {}).items():
            probs = (probas.get("spread") or {}).get(ligne) or {}
            if "home" in prix:
                _log("SPREAD", f"{home} {float(ligne):+g}", probs.get("domicile"), prix["home"])
            if "away" in prix:
                _log("SPREAD", f"{away} {-float(ligne):+g}", probs.get("exterieur"), prix["away"])
    if "TOTAL" in NBA_MARCHES_ACTIFS:
        for ligne, prix in (cotes_match.get("totals") or {}).items():
            probs = (probas.get("total") or {}).get(ligne) or {}
            if "over" in prix:
                _log("TOTAL", f"OVER {float(ligne):g}", probs.get("over"), prix["over"])
            if "under" in prix:
                _log("TOTAL", f"UNDER {float(ligne):g}", probs.get("under"), prix["under"])
    publier_skips(FICHIER_SKIPS_NBA)


def _maj_suivi_skips_nba(odds_cache=None):
    if not skips_actif("NBA"):
        return
    odds_cache = odds_cache if odds_cache is not None else fetch_all_pinnacle_odds_nba()

    def _close(row):
        cote, meta = _extraire_cote_clv_nba(
            row.get("Domicile"), row.get("Exterieur"), row.get("Pari"),
            row.get("Cote_CLV"), odds_cache, retourner_meta=True,
        )
        if not meta.get("trouve"):
            return None
        return cote

    actualiser_clv_n = skips_actualiser_clv(FICHIER_SKIPS_NBA, _close)

    def _settle(row):
        gid = str(row.get("ID_Match") or "").split("|")[0]
        res = get_match_result_nba(
            gid, home=row.get("Domicile"), away=row.get("Exterieur"),
            date_utc=row.get("Kickoff") or row.get("Date"),
        )
        if not res:
            return None
        score_ext, score_dom = res
        gagne, push = regler_pari_nba(
            row.get("Pari"), row.get("Domicile"), row.get("Exterieur"), score_dom, score_ext,
        )
        cote = float(row.get("Cote_Ref") or 0)
        if push:
            return {"statut": "PUSH_FICTIF", "resultat": "PUSH", "pl": "0.00",
                    "score_ext": score_ext, "score_dom": score_dom}
        pl = round(cote - 1.0, 2) if gagne else -1.0
        return {
            "statut": "GAGNE_FICTIF" if gagne else "PERDU_FICTIF",
            "resultat": "GAGNE" if gagne else "PERDU",
            "pl": f"{pl:.2f}",
            "score_ext": score_ext,
            "score_dom": score_dom,
        }

    n_set = regler_skips(FICHIER_SKIPS_NBA, _settle)
    if actualiser_clv_n or n_set:
        publier_skips(FICHIER_SKIPS_NBA)


def _lire_odds_history_nba():
    default = {"games": {}}
    if not os.path.exists(FICHIER_ODDS_HISTORY_NBA):
        return default
    try:
        with open(FICHIER_ODDS_HISTORY_NBA, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {**default, **data}
    except Exception:
        return default


def _sauver_odds_history_nba(data):
    try:
        os.makedirs(NBA_DATA_DIR, exist_ok=True)
        with open(FICHIER_ODDS_HISTORY_NBA, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError as e:
        log_nba(f"⚠️ Historique line-move NBA non sauvé : {e}", level="warning")


def _snapshot_from_cotes_nba(cotes):
    snap = {"ts": datetime.now(timezone.utc).isoformat()}
    if not cotes:
        return snap
    for key_src, key_dst in (("cote_1", "ml_home"), ("cote_2", "ml_away")):
        if key_src in cotes:
            snap[key_dst] = round(float(cotes[key_src]), 3)
    if cotes.get("spreads"):
        snap["spreads"] = {
            str(ligne): {side: round(float(px), 3) for side, px in prix.items()}
            for ligne, prix in cotes["spreads"].items()
        }
    if cotes.get("totals"):
        snap["totals"] = {
            str(ligne): {side: round(float(px), 3) for side, px in prix.items()}
            for ligne, prix in cotes["totals"].items()
        }
    return snap


def _snapshots_equivalents_nba(a, b):
    for key in ("ml_home", "ml_away"):
        try:
            if abs(float(a.get(key) or 0) - float(b.get(key) or 0)) >= 0.005:
                return False
        except (TypeError, ValueError):
            return False
    return (a.get("spreads") == b.get("spreads")) and (a.get("totals") == b.get("totals"))


def enregistrer_snapshots_cotes_nba(matchs, odds_cache):
    """Historise les cotes Pinnacle par match (1 entrée/cycle si mouvement)."""
    if not NBA_LINE_MOVE_ACTIF or not matchs or not odds_cache:
        return
    data = _lire_odds_history_nba()
    games = data.setdefault("games", {})
    now = datetime.now(timezone.utc)
    actifs = set()
    for m in matchs:
        gid = str(m.get("game_id") or "")
        home, away = m.get("domicile"), m.get("exterieur")
        if not gid or not home or not away:
            continue
        actifs.add(gid)
        cotes = get_odds_for_match_nba(home, away, odds_cache)
        if not cotes:
            continue
        snap = _snapshot_from_cotes_nba(cotes)
        entry = games.setdefault(gid, {"home": home, "away": away, "snapshots": []})
        entry["home"], entry["away"] = home, away
        snaps = entry.setdefault("snapshots", [])
        if snaps and _snapshots_equivalents_nba(snaps[-1], snap):
            continue
        snaps.append(snap)
        if NBA_LINE_MAX_SNAPSHOTS > 0 and len(snaps) > NBA_LINE_MAX_SNAPSHOTS:
            entry["snapshots"] = snaps[-NBA_LINE_MAX_SNAPSHOTS:]
    for gid in list(games.keys()):
        if gid in actifs:
            continue
        snaps = games[gid].get("snapshots", [])
        if not snaps:
            del games[gid]
            continue
        try:
            last_ts = datetime.fromisoformat(snaps[-1]["ts"].replace("Z", "+00:00"))
            if (now - last_ts).total_seconds() > 36 * 3600:
                del games[gid]
        except Exception:
            del games[gid]
    _sauver_odds_history_nba(data)


def _cote_reference_candidat_nba(snapshot, candidat, home, away):
    marche = (candidat.get("marche") or "").upper()
    type_pari = candidat.get("type") or ""
    if marche == "ML":
        if f"Victoire {home}" == type_pari:
            return snapshot.get("ml_home")
        if f"Victoire {away}" == type_pari:
            return snapshot.get("ml_away")
    elif marche == "SPREAD" and snapshot.get("spreads"):
        # type: "BOS -5.5" / "NYK +5.5"
        parts = type_pari.rsplit(" ", 1)
        if len(parts) != 2:
            return None
        team, ligne_s = parts
        try:
            ligne = float(ligne_s)
        except ValueError:
            return None
        ligne_home = ligne if team == home else -ligne
        prix = snapshot["spreads"].get(str(ligne_home)) or snapshot["spreads"].get(str(round(ligne_home, 1)))
        if not prix:
            for k, v in snapshot["spreads"].items():
                try:
                    if abs(float(k) - ligne_home) < 0.05:
                        prix = v
                        break
                except ValueError:
                    continue
        if not prix:
            return None
        return prix.get("home") if team == home else prix.get("away")
    elif marche == "TOTAL" and snapshot.get("totals"):
        parts = type_pari.split(" ")
        if len(parts) < 2:
            return None
        side = "over" if parts[0].upper() == "OVER" else "under"
        ligne_s = parts[1]
        prix = snapshot["totals"].get(ligne_s) or snapshot["totals"].get(str(round(float(ligne_s), 1)))
        if not prix:
            try:
                cible = float(ligne_s)
            except ValueError:
                return None
            for k, v in snapshot["totals"].items():
                try:
                    if abs(float(k) - cible) < 0.05:
                        prix = v
                        break
                except ValueError:
                    continue
        if prix:
            return prix.get(side)
    return None


def evaluer_steam_movement_nba(game_id, candidat, home, away):
    """move_pct > 0 = cote allongée = steam contre nous."""
    neutre = {"contre_nous": False, "avec_nous": False, "move_pct": 0.0, "reference": None, "age_min": 0}
    if not NBA_LINE_MOVE_ACTIF:
        return neutre
    snaps = _lire_odds_history_nba().get("games", {}).get(str(game_id), {}).get("snapshots", [])
    if len(snaps) < 2:
        return neutre
    now = datetime.now(timezone.utc)
    ref_snap, age_min = None, 0
    for snap in snaps:
        try:
            ts = datetime.fromisoformat(snap["ts"].replace("Z", "+00:00"))
        except Exception:
            continue
        delta_min = (now - ts).total_seconds() / 60.0
        if delta_min >= NBA_LINE_MIN_AGE_MIN:
            ref_snap = snap
            age_min = int(delta_min)
            break
    if ref_snap is None:
        return neutre
    ref_cote = _cote_reference_candidat_nba(ref_snap, candidat, home, away)
    try:
        cote_actuelle = float(candidat.get("cote_book"))
        ref_cote = float(ref_cote)
    except (TypeError, ValueError):
        return {**neutre, "age_min": age_min}
    if ref_cote <= 1.0 or cote_actuelle <= 1.0:
        return {**neutre, "reference": ref_cote, "age_min": age_min}
    move_pct = (cote_actuelle - ref_cote) / ref_cote
    return {
        "contre_nous": move_pct >= NBA_LINE_STEAM_WARN_PCT,
        "avec_nous": move_pct <= -NBA_LINE_STEAM_WARN_PCT,
        "move_pct": round(move_pct, 4),
        "reference": round(ref_cote, 3),
        "actuelle": round(cote_actuelle, 3),
        "age_min": age_min,
    }


def filtrer_candidats_line_movement_nba(game_id, candidats, home, away, gp_moyen=None):
    """Bloque un candidat contre un steam Pinnacle ; log le move même sans filtre."""
    global _line_move_logue_nba
    if not candidats:
        return candidats
    if not _line_move_logue_nba:
        _line_move_logue_nba = True
        log_nba(
            f"📉 Line movement NBA — actif={NBA_LINE_MOVE_ACTIF} ref ≥{NBA_LINE_MIN_AGE_MIN:g} min, "
            f"block ≥{NBA_LINE_STEAM_BLOCK_PCT:.1%} contre"
        )
    if not NBA_LINE_MOVE_ACTIF:
        for cand in candidats:
            cand["steam"] = evaluer_steam_movement_nba(game_id, cand, home, away)
        return candidats
    edge_min_steam_pct = _edge_minimum_dynamique_nba(gp_moyen) * 100 + NBA_LINE_STEAM_EDGE_EXTRA * 100
    filtres = []
    for cand in candidats:
        steam = evaluer_steam_movement_nba(game_id, cand, home, away)
        cand["steam"] = steam
        move = steam["move_pct"]
        if steam.get("avec_nous") and abs(move) >= NBA_LINE_STEAM_WARN_PCT:
            log_nba(
                f"📈 Steam avec nous — {cand['type']} {move:+.1%} "
                f"({steam.get('reference')}→{steam.get('actuelle')}, {steam['age_min']} min)"
            )
        if move >= NBA_LINE_STEAM_BLOCK_PCT:
            log_nba(
                f"🚫 Steam block — {cand['type']} {move:+.1%} contre nous "
                f"({steam.get('reference')}→{steam.get('actuelle')})"
            )
            continue
        if steam["contre_nous"] and cand.get("inv") and cand["inv"]["edge"] < edge_min_steam_pct:
            log_nba(
                f"🚫 Steam edge insuffisant — {cand['type']} {move:+.1%} contre "
                f"(edge {cand['inv']['edge']:.1f}% < {edge_min_steam_pct:.1f}%)"
            )
            continue
        if steam["contre_nous"]:
            log_nba(
                f"⚠️ Steam contre mais edge OK — {cand['type']} {move:+.1%} "
                f"(edge {cand['inv']['edge']:.1f}%)"
            )
        filtres.append(cand)
    return filtres


def _alerte_ops_nba(cle, message, cooldown_h=6.0):
    now = datetime.now(timezone.utc)
    last = _watchdog_ops_last_nba.get(cle)
    if last and (now - last).total_seconds() < cooldown_h * 3600:
        log_nba(f"🩺 OPS {cle}: {message}")
        return
    _watchdog_ops_last_nba[cle] = now
    log_nba(f"🩺 OPS {cle}: {message}", level="warning")
    envoyer_alerte_systeme_nba(f"🩺 **OPS NBA** — {message}")


def fetch_kalshi_nba_readonly():
    """Collecteur Kalshi lecture seule — aucun pari. Retourne une liste de marchés."""
    if not NBA_KALSHI_ACTIF:
        return []
    url = "https://api.elections.kalshi.com/trade-api/v2/markets"
    try:
        r = requests.get(
            url,
            params={"series_ticker": NBA_KALSHI_SERIE, "status": "open", "limit": 200},
            timeout=15,
        )
        if r.status_code != 200:
            log_nba(f"ℹ️ Kalshi lecture seule HTTP {r.status_code} — skip comparaison", level="warning")
            return []
        markets = (r.json() or {}).get("markets") or []
        out = []
        for mk in markets:
            yes = mk.get("yes_bid") or mk.get("last_price") or mk.get("yes_ask")
            try:
                yes_p = float(yes) / (100.0 if float(yes) > 1.5 else 1.0)
            except (TypeError, ValueError):
                yes_p = None
            out.append({
                "ticker": mk.get("ticker"),
                "title": mk.get("title") or mk.get("subtitle") or "",
                "yes_prob": yes_p,
            })
        if not out:
            log_nba("ℹ️ Kalshi lecture seule : 0 marché NBA ouvert (série vide ou hors saison).")
        return out
    except Exception as e:
        log_nba(f"ℹ️ Kalshi lecture seule indisponible : {e}", level="warning")
        return []


def comparer_kalshi_pinnacle_nba(matchs, odds_cache, kalshi_markets):
    """Log Kalshi vs Pinnacle vs modèle — observation uniquement."""
    if not NBA_KALSHI_ACTIF or not kalshi_markets or not matchs:
        return
    rows = []
    for m in matchs:
        home, away = m.get("domicile"), m.get("exterieur")
        cotes = get_odds_for_match_nba(home, away, odds_cache) if home and away else None
        if not cotes:
            continue
        p_nv_h, p_nv_a = proba_no_vig_shin_2way(cotes.get("cote_1"), cotes.get("cote_2"))
        blob = " ".join(
            str(x.get("title") or "") + " " + str(x.get("ticker") or "") for x in kalshi_markets
        ).upper()
        hit = None
        for mk in kalshi_markets:
            title = f"{mk.get('title') or ''} {mk.get('ticker') or ''}".upper()
            home_name = NBA_TEAMS_MAPPING.get(home, home).upper()
            away_name = NBA_TEAMS_MAPPING.get(away, away).upper()
            if home in title or home_name.split()[-1] in title:
                if away in title or away_name.split()[-1] in title or True:
                    hit = mk
                    break
        rows.append({
            "home": home, "away": away,
            "pinnacle_nv_home": p_nv_h,
            "kalshi_yes": None if not hit else hit.get("yes_prob"),
            "kalshi_ticker": None if not hit else hit.get("ticker"),
        })
        if hit and hit.get("yes_prob") is not None and p_nv_h is not None:
            log_nba(
                f"📚 Kalshi vs Pinnacle {away}@{home} : Kalshi {hit['yes_prob']:.1%} / "
                f"Pinnacle NV home {p_nv_h:.1%} (lecture seule)"
            )
    try:
        os.makedirs(NBA_DATA_DIR, exist_ok=True)
        with open(FICHIER_KALSHI_COMPARE_NBA, "w", encoding="utf-8") as f:
            json.dump({"ts": datetime.now(timezone.utc).isoformat(), "rows": rows}, f)
    except OSError:
        pass


def watchdog_cycle_nba(matchs, cycle_stats):
    """Santé cycle : cache PIT, B2B, mu total, Brier/CLV rolling."""
    if not NBA_WATCHDOG_ACTIF:
        return
    season_str = _nba_season_str(NBA_SEASON)
    cache_path = os.path.join(NBA_DATA_DIR, f"team_game_logs_{season_str}_base.json")
    if os.path.isfile(cache_path):
        age_h = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        if age_h > NBA_PIT_CACHE_JOURS * 24 + 6:
            _alerte_ops_nba("pit_stale", f"cache PIT périmé ({age_h:.0f} h) — {cache_path}")
    else:
        _alerte_ops_nba("pit_missing", f"cache PIT absent : {cache_path}")

    n_b2b = int(cycle_stats.get("n_b2b") or 0)
    n_scored = int(cycle_stats.get("n_scored") or 0)
    if n_scored >= 4 and n_b2b == 0:
        # ~26% des matchs live étaient B2B ; 0 sur une slate scorée est suspect
        _alerte_ops_nba("b2b_zero", f"0 B2B détecté sur {n_scored} match(s) scorés — vérifier dates UTC/schedule")

    mus = cycle_stats.get("mu_totaux") or []
    if mus:
        mu_moy = sum(mus) / len(mus)
        if abs(mu_moy - 226.0) > 12:
            _alerte_ops_nba("mu_total", f"mu total moyen {mu_moy:.1f} loin de ~226 (n={len(mus)})")

    rows = [r for r in _lire_journal_nba() if r.get("Statut") in ("GAGNÉ", "PERDU")]
    if len(rows) >= 30:
        recent = rows[-80:]
        brier_m = brier_c = 0.0
        n_c = 0
        n_clv = 0
        for r in recent:
            try:
                p = 1.0 / float(r.get("Vraie_Cote_Bot") or 0)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            y = 1.0 if r.get("Statut") == "GAGNÉ" else 0.0
            brier_m += (p - y) ** 2
            n_c += 1
            if str(r.get("CLV_OK") or "").upper() == "OUI":
                n_clv += 1
                try:
                    pc = 1.0 / float(r.get("Cote_CLV") or 0)
                    brier_c += (pc - y) ** 2
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
        if n_c:
            bm = brier_m / n_c
            cov = n_clv / max(len(recent), 1)
            msg = (
                f"calibration récente : Brier modèle {bm:.3f} (n={n_c}) vs "
                f"Brier close {((brier_c / n_clv) if n_clv else float('nan')):.3f}, "
                f"CLV coverage {cov:.0%} — le modèle est moins bon que la clôture, "
                f"ce n'est pas une panne de cache"
            )
            if n_clv >= 15:
                bc = brier_c / n_clv
                if bm > bc + 0.02:
                    _alerte_ops_nba("brier_close", msg, cooldown_h=24.0)
                    return
            log_nba(f"🩺 Watchdog : {msg}")
            if cov < 0.5:
                _alerte_ops_nba("clv_cov", f"CLV coverage rolling {cov:.0%} < 50%")


def _ligne_principale_spread_nba(cotes):
    spreads = (cotes or {}).get("spreads") or {}
    if not spreads:
        return None
    # Ligne dont les cotes sont les plus proches de 1.91
    best, best_gap = None, 9e9
    for ligne, prix in spreads.items():
        try:
            gap = abs(float(prix.get("home") or 0) - 1.91) + abs(float(prix.get("away") or 0) - 1.91)
        except (TypeError, ValueError):
            continue
        if gap < best_gap:
            best, best_gap = ligne, gap
    return best


def _ligne_principale_total_nba(cotes):
    totals = (cotes or {}).get("totals") or {}
    if not totals:
        return None
    best, best_gap = None, 9e9
    for ligne, prix in totals.items():
        try:
            gap = abs(float(prix.get("over") or 0) - 1.91) + abs(float(prix.get("under") or 0) - 1.91)
        except (TypeError, ValueError):
            continue
        if gap < best_gap:
            best, best_gap = ligne, gap
    return best


def run_sniper_nba():
    """Boucle live principale — scan du programme du jour, cotes Pinnacle,
    moteur mathématique + shrink marché, edge/Kelly, journal + Telegram
    (paper trading `NBA_DRY_RUN`, pattern `run_sniper` NHL)."""
    mode = "DRY RUN (paper trading)" if NBA_DRY_RUN else "LIVE"
    log_nba(f"🤖 Lancement Sniper NBA — mode {mode}")
    if not _acquerir_verrou_instance_nba():
        return
    assurer_journal_nba_existe()
    _dedupliquer_journal_nba()
    _reparer_clv_aberrants_nba()
    _backfill_clv_historique_nba()
    if NBA_DRY_RUN:
        log_nba("🧪 NBA_DRY_RUN actif : Telegram paper + écriture journal (pas de mise réelle).")
    if NBA_ODDS_INCLUDE_PRESEASON:
        log_nba("🏀 Odds présaison inclus (basketball_nba_preseason) — smoke paper avant tip-off régulière.")
    if NBA_TOUS_CANDIDATS_ACTIF:
        log_nba("📚 Paper multi-marchés — au plus 1 pari / marché / match (meilleur edge SPREAD, TOTAL).")
    else:
        log_nba("📚 Mode max-edge — 1 seul pari par match.")
    cap_label = f"{NBA_MISE_MAX_PCT}% bankroll" if NBA_MISE_MAX_PCT > 0 else "Kelly pur (pas de cap %)"
    log_nba(f"💶 Cap mise : {cap_label} | journal → {FICHIER_JOURNAL_NBA}")
    if NBA_ML_DEMANDE_IGNORE:
        log_nba("ℹ️ NBA_MARCHES_ACTIFS contenait ML — ignoré (moneyline abandonné, redondant avec l'handicap).")
    log_nba("🎯 Moneyline abandonné — analyse et paris : handicap asiatique + over/under.")
    if NBA_FICHE_ACTIF:
        log_nba(f"🖼️ Fiches projection actives → {FICHIER_PROJECTIONS_NBA}")
    if NBA_SIM_ACTIF and numpy_disponible():
        log_nba(f"🎲 Simulations NBA actives — {NBA_SIM_N:,} tirages / match (scores entiers + prolongation).")
    elif NBA_SIM_ACTIF:
        log_nba("⚠️ NBA_SIM_ACTIF mais numpy absent — probas formule.", level="warning")
    log_nba(
        f"🎯 Marchés actifs : {', '.join(sorted(NBA_MARCHES_ACTIFS)) or 'aucun'} | "
        f"edge min {NBA_EDGE_MIN:.0%}"
        + (
            f" + dynamique jusqu'à +{NBA_EDGE_DYNAMIQUE_EXTRA:.0%} à 0 GP → plein à "
            f"{NBA_EDGE_DYNAMIQUE_GP_PLEIN:.0f} GP moy./match" if NBA_EDGE_DYNAMIQUE_ACTIF else ""
        )
    )
    if NBA_MARCHE_SHRINK_ACTIF:
        log_nba(
            f"⚖️ Shrinkage marché actif — confiance modèle {NBA_MODEL_TRUST_MIN:.0%} à 0 GP → "
            f"{NBA_MODEL_TRUST_MAX:.0%} à {NBA_MODEL_TRUST_GP_PLEIN:.0f}+ GP (reste : no-vig Pinnacle Shin)"
        )
    if NBA_ATTENDRE_LINEUPS_CONFIRMES:
        parts = ["⏳ Gate lineups actif —"]
        if NBA_LINEUP_ROTOWIRE_ACTIF:
            parts.append("Rotowire/ESPN **confirmed** only")
            if NBA_LINEUP_ACCEPT_EXPECTED:
                parts.append(
                    f"(soft Expected ≤{NBA_LINEUP_EXPECTED_MINUTES:g} min)"
                )
        elif NBA_LINEUP_REQUIRE_STARTERS:
            parts.append("5 starters ESPN chaque côté")
        else:
            parts.append(f"injuries ≤{NBA_LINEUP_CONFIRM_MINUTES:g} min avant tip")
        log_nba(" ".join(parts))
    if NBA_ABSENCES_ACTIF:
        log_nba(
            f"🩹 Absences v2 — scale {NBA_STAR_IMPACT_SCALE:g}, opp share {NBA_ABSENCE_OPP_SHARE:.0%}, "
            f"Out/Doubtful (MPG≥{NBA_STAR_MIN_MPG:g}), Questionable {NBA_ABSENCE_QUESTIONABLE_WEIGHT:.0%}. "
            f"TOTAL skip si |Δμ total| > {NBA_TOTAL_SKIP_ABS_PTS:g} pts."
        )
    else:
        log_nba("🩹 Absences désactivées (shadow) — mu ratings seulement.")
    log_nba(
        f"🛡️ Gardes paper — edge max {NBA_EDGE_MAX:.0%}, trust modèle "
        f"{NBA_MODEL_TRUST_MIN:.0%}→{NBA_MODEL_TRUST_MAX:.0%}, "
        f"no-vig={'oui' if NBA_EDGE_NOVIG else 'non'}, "
        f"1 marché/match={'non' if NBA_TOUS_CANDIDATS_ACTIF else 'oui'}."
    )

    while True:
        try:
            _marches_reserves_cycle_nba.clear()
            lancer_la_balayeuse_nba()
            _invalider_pit_index_memo()
            _espn_scoreboard_cache.clear()

            odds_cache = fetch_all_pinnacle_odds_nba()
            etats_idx = _index_etats_scoreboard_nba()
            _reparer_clv_aberrants_nba(odds_cache=odds_cache, etats_index=etats_idx)
            nb_attente = compter_paris_en_attente_nba()
            log_nba(f"🕵️ Tracking CLV ({nb_attente} pari(s) en attente)...")
            traquer_et_actualiser_clv_nba(odds_cache=odds_cache, etats_index=etats_idx)
            _maj_suivi_skips_nba(odds_cache=odds_cache)

            bankroll_actuelle = calculer_bankroll_dynamique_nba()
            log_nba(f"💰 Capital Dynamique Disponible : {bankroll_actuelle} €")

            matchs = get_nba_games_today(odds_cache=odds_cache)
            opportunites = []
            cycle_stats = {"n_scored": 0, "n_b2b": 0, "mu_totaux": []}
            fiches_cycle = []
            enregistrer_snapshots_cotes_nba(matchs, odds_cache)
            kalshi_mkts = fetch_kalshi_nba_readonly() if matchs else []
            comparer_kalshi_pinnacle_nba(matchs, odds_cache, kalshi_mkts)
            # Ne pas spammer stats.nba.com (timeouts PA) s'il n'y a rien à scorer
            player_stats = None
            if NBA_ABSENCES_ACTIF and matchs:
                player_stats = fetch_player_stats_nba()

            n_attente_lineups = 0
            if not matchs:
                log_nba("🏀 Aucun match NBA éligible dans la fenêtre de scan — veille active.")
            else:
                log_nba(f"🏀 {len(matchs)} match(s) dans la fenêtre de scan.")

            rw_cache = fetch_rotowire_lineups_nba() if (
                matchs and (NBA_ATTENDRE_LINEUPS_CONFIRMES or NBA_ABSENCES_ACTIF)
            ) else {}

            for m in matchs:
                home, away = m.get("domicile"), m.get("exterieur")
                if not home or not away:
                    continue

                tip_utc = _parse_utc_nba(m.get("date_utc"))
                lineup_info = fetch_lineups_injuries_nba(
                    home, away, date_utc=m.get("date_utc"), rotowire_cache=rw_cache,
                )
                lineups_ok = lineups_sont_confirmes_nba(lineup_info, tip_utc)
                attente_lineups = NBA_ATTENDRE_LINEUPS_CONFIRMES and not lineups_ok
                if attente_lineups:
                    n_attente_lineups += 1
                    mins = (
                        (tip_utc - datetime.now(timezone.utc)).total_seconds() / 60.0
                        if tip_utc else float("nan")
                    )
                    log_nba(
                        f"⏳ Attente lineups — {away} @ {home} "
                        f"(src={lineup_info.get('source')}, "
                        f"status={lineup_info.get('lineup_status')}, "
                        f"starters {lineup_info.get('starters_away')}/"
                        f"{lineup_info.get('starters_home')}, "
                        f"tip−{mins:.0f} min) — skip"
                    )

                cotes_match = get_odds_for_match_nba(home, away, odds_cache, log_si_absent=True)
                if not cotes_match:
                    continue

                date_ref = (m.get("date_utc") or datetime.now(timezone.utc).isoformat())[:10]
                if not m.get("date_utc"):
                    log_nba(
                        f"⚠️ date_utc manquant pour {away} @ {home} — repli date UTC du jour, B2B suspect.",
                        level="warning",
                    )
                lignes_spread = list(cotes_match.get("spreads", {}).keys())
                lignes_total = list(cotes_match.get("totals", {}).keys())
                probas = calculer_probabilites_match_nba(
                    home, away, date_ref, lignes_spread=lignes_spread, lignes_total=lignes_total,
                )
                mu_home_raw, mu_away_raw = probas.get("mu_home"), probas.get("mu_away")
                d_mu_h, d_mu_a, abs_detail = calculer_impact_absences_nba(
                    home, away, lineup_info.get("absences") or {}, player_stats=player_stats,
                )
                if abs_detail:
                    log_nba(
                        f"🩹 Absences {away} @ {home} : {abs_detail} (Δμ H{d_mu_h:+.1f}/A{d_mu_a:+.1f}) "
                        f"| mu brut {mu_away_raw:.1f}-{mu_home_raw:.1f}"
                    )
                    probas = ajuster_probas_apres_absences_nba(
                        probas, d_mu_h, d_mu_a, lignes_spread=lignes_spread, lignes_total=lignes_total,
                    )
                    log_nba(
                        f"   mu après absences {probas.get('mu_away'):.1f}-{probas.get('mu_home'):.1f} "
                        f"(Δtotal {probas.get('delta_total_absences', 0):+.1f})"
                    )
                if abs(float(probas.get("delta_total_absences") or 0.0)) > NBA_TOTAL_SKIP_ABS_PTS:
                    log_nba(
                        f"⏭️ TOTAL skip absences — {away} @ {home} "
                        f"|Δμ total|={abs(float(probas.get('delta_total_absences') or 0)):.1f} pts"
                    )

                cycle_stats["n_scored"] += 1
                if probas.get("home_b2b") or probas.get("away_b2b"):
                    cycle_stats["n_b2b"] += 1
                cycle_stats["mu_totaux"].append(float(probas.get("mu_home") or 0) + float(probas.get("mu_away") or 0))
                log_nba(
                    f"📋 {away} @ {home} B2B ext/dom="
                    f"{'OUI' if probas.get('away_b2b') else 'NON'}/"
                    f"{'OUI' if probas.get('home_b2b') else 'NON'} "
                    f"repos {probas.get('away_rest_jours')}/{probas.get('home_rest_jours')} "
                    f"μ {probas.get('mu_away'):.1f}-{probas.get('mu_home'):.1f} "
                    f"ligne T {_ligne_principale_total_nba(cotes_match)} "
                    f"S {_ligne_principale_spread_nba(cotes_match)}"
                )

                if NBA_FICHE_ACTIF:
                    try:
                        fiches_cycle.append(construire_fiche_nba(
                            home=home,
                            away=away,
                            probas=probas,
                            ligne_spread=_ligne_principale_spread_nba(cotes_match),
                            ligne_total=_ligne_principale_total_nba(cotes_match),
                            meta={
                                "game_id": m.get("game_id"),
                                "date_utc": m.get("date_utc"),
                                "lineups_confirmes": bool(lineups_ok),
                                "attente_lineups": bool(attente_lineups),
                                "absences": abs_detail or "",
                                "b2b_home": bool(probas.get("home_b2b")),
                                "b2b_away": bool(probas.get("away_b2b")),
                            },
                        ))
                    except (TypeError, ValueError, KeyError) as e:
                        log_nba(f"⚠️ Fiche projection {away} @ {home} : {e}", level="warning")

                gp_moyen = (probas["rating_home"].get("gp", 0) + probas["rating_away"].get("gp", 0)) / 2.0
                probas_cal = calibrer_probabilites_platt_nba(probas)
                probas_shrink = shrink_probabilites_vers_marche_nba(probas_cal, cotes_match, gp_moyen)

                candidats = _construire_candidats_pari_nba(
                    {"home": home, "away": away}, probas_shrink, cotes_match, bankroll_actuelle, gp_moyen,
                )
                candidats = filtrer_candidats_line_movement_nba(
                    m.get("game_id"), candidats, home, away, gp_moyen=gp_moyen,
                )
                paris_retenus = [] if attente_lineups else _selectionner_paris_nba(candidats)
                raison_skip = "LINEUPS" if attente_lineups else "SELECTION"
                _journaliser_ecartes_nba(
                    {"home": home, "away": away, "game_id": m.get("game_id"), "date_utc": m.get("date_utc")},
                    probas_shrink, cotes_match,
                    [p.get("type") for p in paris_retenus],
                    raison_skip,
                    candidat_types=[c.get("type") for c in candidats],
                )
                if attente_lineups:
                    continue
                if not paris_retenus:
                    log_nba(
                        f"— Pas d'edge ≥ {_edge_minimum_dynamique_nba(gp_moyen):.0%} "
                        f"(GP moy {gp_moyen:.0f}) — {away} @ {home}"
                    )
                    continue

                for pari in paris_retenus:
                    marche = (pari.get("marche") or _marche_depuis_type_pari_nba(pari.get("type"))).upper()
                    # Journal : détail de la ligne ; claim mémoire AVANT écriture (anti double Always-on)
                    id_journal = f"{m['game_id']}|{pari['type']}"
                    if not reserver_marche_nba(m["game_id"], marche):
                        log_nba(
                            f"⏭️ Marché {marche} déjà pris — skip {pari['type']} ({away} @ {home})"
                        )
                        continue
                    opportunites.append({
                        "home": home, "away": away, "id_match": id_journal,
                        "id_dedup": _cle_dedup_marche_nba(m["game_id"], marche),
                        "date_utc": m.get("date_utc"),
                        "best_pari": pari,
                        "mu_home": probas.get("mu_home"), "mu_away": probas.get("mu_away"),
                        "mu_home_raw": mu_home_raw, "mu_away_raw": mu_away_raw,
                        "home_b2b": bool(probas.get("home_b2b", False)),
                        "away_b2b": bool(probas.get("away_b2b", False)),
                        "lineups_confirmes": lineups_ok,
                        "impact_abs_home": d_mu_h, "impact_abs_away": d_mu_a,
                        "absences_detail": abs_detail,
                        "ligne_spread": _ligne_principale_spread_nba(cotes_match),
                        "ligne_total": _ligne_principale_total_nba(cotes_match),
                        "move_pct": (pari.get("steam") or {}).get("move_pct"),
                    })

            for opp in opportunites:
                _executer_opportunite_nba(opp)

            publier_projections_nba(fiches_cycle)
            watchdog_cycle_nba(matchs, cycle_stats)
            log_nba(
                f"🩺 Cycle : scorés={cycle_stats['n_scored']} B2B={cycle_stats['n_b2b']} "
                f"mu_tot_moy="
                + (
                    f"{(sum(cycle_stats['mu_totaux']) / len(cycle_stats['mu_totaux'])):.1f}"
                    if cycle_stats["mu_totaux"] else "—"
                )
            )

            # Poll plus souvent : tip proche (CLV) ou lineups encore manquants
            sleep_s = 900.0
            maintenant = datetime.now(timezone.utc)
            if NBA_CLV_POLL_PROCHE_TIP_H > 0 and NBA_CLV_POLL_PROCHE_TIP_S > 0:
                try:
                    for row in _lire_journal_nba():
                        if row.get("Statut") != "EN ATTENTE":
                            continue
                        tip = _tip_utc_match_nba(
                            row.get("Domicile"), row.get("Exterieur"), odds_cache,
                        )
                        if tip and 0 <= (tip - maintenant).total_seconds() <= NBA_CLV_POLL_PROCHE_TIP_H * 3600:
                            sleep_s = min(sleep_s, NBA_CLV_POLL_PROCHE_TIP_S)
                            break
                except OSError:
                    pass
            if (
                n_attente_lineups > 0
                and NBA_LINEUP_POLL_PROCHE_TIP_H > 0
                and NBA_LINEUP_POLL_PROCHE_TIP_S > 0
            ):
                for m in matchs:
                    tip = _parse_utc_nba(m.get("date_utc"))
                    if tip and 0 <= (tip - maintenant).total_seconds() <= NBA_LINEUP_POLL_PROCHE_TIP_H * 3600:
                        sleep_s = min(sleep_s, NBA_LINEUP_POLL_PROCHE_TIP_S)
                        break
            time.sleep(sleep_s)
        except Exception as e:
            log_nba(f"⚠️ Erreur système NBA : {e}", level="error")
            traceback.print_exc()
            time.sleep(60)


if __name__ == "__main__":
    manquants = []
    if not ODDS_API_KEY:
        manquants.append("API_ODDS_KEY")
    if not NBA_TELEGRAM_TOKEN:
        manquants.append("NBA_TELEGRAM_TOKEN/TELEGRAM_TOKEN")
    if not NBA_TELEGRAM_CHAT_ID:
        manquants.append("NBA_TELEGRAM_CHAT_ID/TELEGRAM_CHAT_ID")
    if manquants:
        log_nba(f"⚠️ Variables manquantes ({', '.join(manquants)}) — vérifier {load_project_env}", level="warning")
    run_sniper_nba()
