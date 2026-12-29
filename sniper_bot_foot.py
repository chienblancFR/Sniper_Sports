import ftplib
import requests, json, os, time, logging, csv, signal, shutil, unicodedata
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize
from thefuzz import process
from datetime import datetime, timedelta, timezone
from config_env import load_project_env

load_project_env("foot")
from skips_journal import (
    actualiser_clv as skips_actualiser_clv,
    chemin_skips,
    enregistrer_skips_batch,
    publier_skips,
    regler_skips,
    skips_actif,
    skips_edge_min_pct,
)
from odds_devig import cote_fair_2way
import foot_model_core as fmc
from foot_params import RHO_DEFAULT, get_dc_half_life_days, get_dc_xg_blend, get_n_prior, get_rho_fallback, xg_decay_rate
from utils import (
    appliquer_calibrateur_ah,
    get_cible_clv_ligue,
    get_ev_min_spreads_ligue,
    load_calibration_ah,
    FOOT_CALIB_AH_FILE_DEFAULT,
)
import asyncio
import aiohttp
import aiosqlite

# ==========================================
# 💾 0. CONFIGURATION LOGS & BASE DE DONNÉES
# ==========================================
logging.basicConfig(
    filename='sniper_activity.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%d/%m/%Y %H:%M:%S'
)

def log_info(msg):
    print(msg)
    logging.info(msg)

async def init_db():
    """Ouvre une connexion persistante et crée les tables si nécessaire."""
    global db_conn
    db_conn = await aiosqlite.connect("sniper_data.db")
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS xg_cache
                          (cle TEXT PRIMARY KEY, xg_p REAL, xg_c REAL, timestamp DATETIME)''')
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS paris_log
                          (id_match INTEGER, equipe TEXT, handicap REAL, cote_prise REAL,
                           mise REAL, cote_cloture REAL DEFAULT 0.0, edge_detecte REAL,
                           p_modele REAL, clv REAL DEFAULT 0.0, statut TEXT DEFAULT 'PENDING',
                           resultat REAL DEFAULT 0.0, ligue TEXT, is_lineup_official INTEGER,
                           timestamp TEXT,
                           PRIMARY KEY (id_match, equipe, handicap))''')
    # Accumulateur de scores pour l'estimation dynamique de ρ par ligue/saison
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS scores_matchs
                          (id_match INTEGER PRIMARY KEY, ligue_id INTEGER,
                           saison INTEGER, buts_dom INTEGER, buts_ext INTEGER)''')
    # Table de couverture xG par ligue (auto-détectée au démarrage)
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS xg_couverture_ligue
                          (ligue_id INTEGER PRIMARY KEY, a_xg INTEGER DEFAULT 0,
                           teste_le TEXT)''')
    # Migration : ajout colonne is_xg si table xg_cache existait déjà sans elle
    try:
        await db_conn.execute("ALTER TABLE xg_cache ADD COLUMN is_xg INTEGER DEFAULT 0")
    except Exception:
        pass  # Colonne déjà présente
    # Table des paramètres DC complets (α, β, γ, ρ) par équipe/ligue/saison
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS dc_params
                          (ligue_id INTEGER, saison INTEGER, team_id INTEGER,
                           attack REAL, defense REAL, home_adv REAL, rho REAL,
                           computed_at TEXT,
                           PRIMARY KEY (ligue_id, saison, team_id))''')
    # Migration : IDs d'équipes + date de match dans scores_matchs
    for migration in [
        "ALTER TABLE scores_matchs ADD COLUMN team_dom_id INTEGER DEFAULT NULL",
        "ALTER TABLE scores_matchs ADD COLUMN team_ext_id INTEGER DEFAULT NULL",
        "ALTER TABLE scores_matchs ADD COLUMN match_date TEXT DEFAULT NULL",
    ]:
        try:
            await db_conn.execute(migration)
        except Exception:
            pass  # Colonne déjà présente
    # Migration : colonnes CLV enrichies (équipes Odds API + kickoff + flag notification)
    for migration in [
        "ALTER TABLE paris_log ADD COLUMN equipe_dom TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN equipe_ext TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN kickoff TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN clv_notifie INTEGER DEFAULT 0",
        "ALTER TABLE paris_log ADD COLUMN clv_fail_notifie INTEGER DEFAULT 0",
    ]:
        try:
            await db_conn.execute(migration)
        except Exception:
            pass  # Colonne déjà présente
    # Audit XI probable (H-24) vs lineup officielle (H-1) — Telegram avant KO
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS xi_audit
                          (fixture_id INTEGER, team_id INTEGER,
                           equipe TEXT, adversaire TEXT, venue TEXT,
                           ligue TEXT, kickoff TEXT,
                           xi_probable TEXT, xi_officiel TEXT,
                           n_probable INTEGER DEFAULT 0,
                           n_overlap INTEGER DEFAULT 0,
                           n_missing INTEGER DEFAULT 0,
                           ok INTEGER DEFAULT 0,
                           notifie INTEGER DEFAULT 0,
                           timestamp_probable TEXT,
                           timestamp_officiel TEXT,
                           PRIMARY KEY (fixture_id, team_id))''')
    # Historique Pinnacle (1 ligne par changement de cote/ligne/limite) — analyse mouvements + steam
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS odds_events
                          (event_id TEXT PRIMARY KEY, sport_key TEXT, ligue_id INTEGER,
                           ligue TEXT, home TEXT, away TEXT, kickoff TEXT,
                           first_seen TEXT, last_seen TEXT)''')
    await db_conn.execute('''CREATE TABLE IF NOT EXISTS odds_snapshots
                          (event_id TEXT, ligue_id INTEGER, market TEXT, selection TEXT,
                           line REAL, price REAL, ts TEXT, heures_avant_ko REAL,
                           is_opening INTEGER DEFAULT 0, bet_limit REAL DEFAULT NULL)''')
    await db_conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_snap_evt ON odds_snapshots (event_id, market, selection, ts)"
    )
    try:
        await db_conn.execute("ALTER TABLE odds_snapshots ADD COLUMN bet_limit REAL DEFAULT NULL")
    except Exception:
        pass  # Colonne déjà présente
    # Suivi enrichi des paris (timing, ouverture, clôture no-vig, version modèle)
    for migration in [
        "ALTER TABLE paris_log ADD COLUMN event_id TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN marche TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN heures_avant_ko REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN cote_ouverture REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN ligne_ouverture REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN ligne_cloture REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN ligne_changee INTEGER DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN p_novig_prise REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN p_novig_cloture REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN clv_novig REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN p_brut REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN ev_modele REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN lambda_dom REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN lambda_ext REAL DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN tier TEXT DEFAULT NULL",
        "ALTER TABLE paris_log ADD COLUMN version_modele TEXT DEFAULT NULL",
    ]:
        try:
            await db_conn.execute(migration)
        except Exception:
            pass
    await db_conn.commit()

semaphore = None
db_lock = None
db_conn = None  # Connexion persistante — ouverte une seule fois dans init_db

# --- 🛡️ CACHES GLOBAUX ---
cache_standings = {}
cache_heures_matchs = {}

# ==========================================
# ⚙️ 1. SECRETS & PARAMÈTRES (LE BIG 3)
# ==========================================
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY")
API_ODDS_KEY = os.getenv("API_ODDS_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
API_METEO_KEY = os.getenv("OPENWEATHER_KEY")

KELLY_FRAC = 0.05       # Fraction Kelly de base (ajustée dynamiquement selon le drawdown)
KELLY_COURANT = 0.05   # Mise à jour chaque cycle par actualiser_kelly_adaptatif()

def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, str(default)).strip().lower()
    return v in ("1", "true", "yes", "on")

FOOT_KELLY_BRIER_ACTIF = _env_bool("FOOT_KELLY_BRIER_ACTIF", True)
FOOT_KELLY_BRIER_FENETRE = int(os.environ.get("FOOT_KELLY_BRIER_FENETRE", "40"))
FOOT_KELLY_BRIER_MIN_PARIS = int(os.environ.get("FOOT_KELLY_BRIER_MIN_PARIS", "20"))
FOOT_KELLY_BSS_SENSIBILITE = float(os.environ.get("FOOT_KELLY_BSS_SENSIBILITE", "0.30"))
FOOT_KELLY_BSS_MULT_MIN = float(os.environ.get("FOOT_KELLY_BSS_MULT_MIN", "0.4"))

# Tracker CLV (Telegram H-1h / H-5min) — ligne exacte, repli proche si retirée de l'API
FOOT_CLV_LIGNE_TOL = float(os.environ.get("FOOT_CLV_LIGNE_TOL", "0.26"))
FOOT_CLV_SCORE_MIN = int(os.environ.get("FOOT_CLV_SCORE_MIN", "80"))
FOOT_CLV_SCORE_MIN_RELAX = int(os.environ.get("FOOT_CLV_SCORE_MIN_RELAX", "75"))
FOOT_CLV_ALERT_ECHEC = _env_bool("FOOT_CLV_ALERT_ECHEC", True)
FOOT_CLV_DOUBLE_PASS = _env_bool("FOOT_CLV_DOUBLE_PASS", True)

# Alerte monitoring CLV moyen (Telegram only — n'influence ni EV ni Kelly)
FOOT_CLV_ALERT_MOYENNE = _env_bool("FOOT_CLV_ALERT_MOYENNE", True)
FOOT_CLV_ALERT_FENETRE = int(os.environ.get("FOOT_CLV_ALERT_FENETRE", "20"))
FOOT_CLV_ALERT_SEUIL = float(os.environ.get("FOOT_CLV_ALERT_SEUIL", "-0.02"))
FOOT_CLV_ALERT_COOLDOWN_H = float(os.environ.get("FOOT_CLV_ALERT_COOLDOWN_H", "12"))
_dernier_alerte_clv_moyenne: datetime | None = None

# Fenêtre prise de paris : dès l'ouverture Pinnacle (0 = sans limite haute) jusqu'à H-MIN
FOOT_SCAN_HEURES_MAX = float(os.environ.get("FOOT_SCAN_HEURES_MAX", "168"))
FOOT_SCAN_HEURES_MIN = float(os.environ.get("FOOT_SCAN_HEURES_MIN", "0.25"))
# Cadence fixe du cycle (snapshots Pinnacle + EV sur cote courante)
FOOT_SCAN_INTERVAL_SEC = int(os.environ.get("FOOT_SCAN_INTERVAL_SEC", "300"))
# Cache λ/matrice par match (h) — recalcul aussi à H<6 (météo) et H≤1.5 (compo officielle)
FOOT_MODEL_TTL_H = float(os.environ.get("FOOT_MODEL_TTL_H", "6"))
# Cache liste fixtures ligue (min) — évite 1 appel API-Football / ligue / cycle
FOOT_FIXTURES_TTL_MIN = float(os.environ.get("FOOT_FIXTURES_TTL_MIN", "30"))
# Historique Pinnacle toutes ligues dans odds_snapshots (sniper_data.db)
FOOT_SNAPSHOTS_ACTIF = _env_bool("FOOT_SNAPSHOTS_ACTIF", True)
# Tracker CLV : re-fetch event odds seulement dans les N dernières heures avant KO
FOOT_CLV_TRACK_HEURES = float(os.environ.get("FOOT_CLV_TRACK_HEURES", "3"))
# Report : annuler un pari PENDING si le coup d'envoi bouge de plus de N heures
FOOT_REPORT_ECART_H = float(os.environ.get("FOOT_REPORT_ECART_H", "12"))

# Calibration P(couverture) AH — foot_calibration_ah.json (--fit-calibration platt)
FOOT_CALIB_AH = _env_bool("FOOT_CALIB_AH", False)
FOOT_CALIB_AH_FILE = os.environ.get("FOOT_CALIB_AH_FILE", FOOT_CALIB_AH_FILE_DEFAULT)

# Preset P1 volume AH (parité backtest --p1-ah) : EV max 9 %, EV min par tier
# Cap / ligue / saison désactivé (0) : first-come live ≠ top-EV backtest
FOOT_P1_AH = _env_bool("FOOT_P1_AH", True)
FOOT_EV_MAX_AH = float(os.environ.get("FOOT_EV_MAX_AH", "0.09"))
FOOT_EV_MIN_AH_TIER = _env_bool("FOOT_EV_MIN_AH_TIER", True)
FOOT_AH_MAX_LIGUE_SAISON = int(os.environ.get("FOOT_AH_MAX_LIGUE_SAISON", "0"))

# Kill-switch marchés (comme NHL_MARCHES_ACTIFS) — spreads, totals
FOOT_MARCHES_ACTIFS = {
    m.strip().lower()
    for m in os.environ.get("FOOT_MARCHES_ACTIFS", "spreads,totals").split(",")
    if m.strip()
} & {"spreads", "totals"}

# Gel AH par ligue (IDs API-Football) — live bilan : MLS, Allsvenskan, Eliteserien, LaLiga 2
FOOT_AH_LIGUES_EXCLUES = {
    int(x.strip())
    for x in os.environ.get("FOOT_AH_LIGUES_EXCLUES", "").split(",")
    if x.strip().isdigit()
}

# Preset P1 totals (resserrer volume automne) — EV max + tier EV min
FOOT_P1_TOTALS = _env_bool("FOOT_P1_TOTALS", True)
FOOT_EV_MAX_TOTALS = float(os.environ.get("FOOT_EV_MAX_TOTALS", "0.09"))
FOOT_EV_MIN_TOTALS_TIER = _env_bool("FOOT_EV_MIN_TOTALS_TIER", True)
# Gel totals optionnel (IDs) — vide par défaut ; P1 totals suffit en premier
FOOT_TOTALS_LIGUES_EXCLUES = {
    int(x.strip())
    for x in os.environ.get("FOOT_TOTALS_LIGUES_EXCLUES", "").split(",")
    if x.strip().isdigit()
}
_CALIB_AH_STORE: dict = {}

# Filtre fatigue / congestion / coupe Europe — AH only (totaux inchangés)
FOOT_FATIGUE_AH_ACTIF = _env_bool("FOOT_FATIGUE_AH_ACTIF", True)
FOOT_FATIGUE_FENETRE_J = float(os.environ.get("FOOT_FATIGUE_FENETRE_J", "7"))
# Skip AH si déjà ≥ (MAX-1) matchs FT dans la fenêtre (MAX=3 → 2 joués = 3e match)
FOOT_FATIGUE_MAX_MATCHS = int(os.environ.get("FOOT_FATIGUE_MAX_MATCHS", "3"))
FOOT_FATIGUE_MIN_REPOS_J = float(os.environ.get("FOOT_FATIGUE_MIN_REPOS_J", "3"))  # 0 = off
FOOT_FATIGUE_CUP_ACTIF = _env_bool("FOOT_FATIGUE_CUP_ACTIF", True)
FOOT_FATIGUE_CUP_HEURES = float(os.environ.get("FOOT_FATIGUE_CUP_HEURES", "72"))
FOOT_FATIGUE_AH_MODE = os.environ.get("FOOT_FATIGUE_AH_MODE", "either").strip().lower()
# UEFA CL / EL / Conference (API-Football)
_UEFA_LIGUE_IDS = {2, 3, 848}
_cache_calendrier_equipe: dict[tuple, list] = {}

# Steam / line movement (live only — snapshots odds_snapshots, pas de BT)
FOOT_STEAM_ACTIF = _env_bool("FOOT_STEAM_ACTIF", True)
FOOT_STEAM_TOTALS_ACTIF = _env_bool("FOOT_STEAM_TOTALS_ACTIF", True)
FOOT_STEAM_MIN_AGE_MIN = int(os.environ.get("FOOT_STEAM_MIN_AGE_MIN", "45"))
# Référence steam = dernier snapshot vieux d'au moins N min (sinon ouverture si ≥ MIN_AGE)
FOOT_STEAM_FENETRE_MIN = int(os.environ.get("FOOT_STEAM_FENETRE_MIN", "360"))
# Équivalent prix d'un changement de ligne de 0.25 (ex. −0.5 → −0.25 contre nous)
FOOT_STEAM_PCT_PAR_QUART = float(os.environ.get("FOOT_STEAM_PCT_PAR_QUART", "0.08"))
FOOT_STEAM_WARN_PCT = float(os.environ.get("FOOT_STEAM_WARN_PCT", "0.025"))
FOOT_STEAM_BLOCK_PCT = float(os.environ.get("FOOT_STEAM_BLOCK_PCT", "0.05"))
FOOT_STEAM_EV_EXTRA = float(os.environ.get("FOOT_STEAM_EV_EXTRA", "0.015"))

# Shrink AH : p_final = w*p_modele + (1-w)*p_novig Pinnacle (totaux : foot_model_core)
FOOT_AH_SHRINK_ACTIF = _env_bool("FOOT_AH_SHRINK_ACTIF", True)
FOOT_AH_SHRINK_W = float(os.environ.get("FOOT_AH_SHRINK_W", "0.70"))  # poids modèle
# Skip AH si |p_modèle − p_Pin no-vig| trop grand (surconfiance) — 0 = off
FOOT_AH_MAX_DESACCORD = float(os.environ.get("FOOT_AH_MAX_DESACCORD", "0.08"))
_steam_logue = False

# XI probable (H-24) : malus λ si titulaires habituels absents (blessures) — live only
FOOT_XI_PROBABLE_ACTIF = _env_bool("FOOT_XI_PROBABLE_ACTIF", True)
FOOT_XI_TOLERANCE = int(os.environ.get("FOOT_XI_TOLERANCE", "2"))  # absents XI type sans malus
FOOT_XI_MALUS_PAR_ABSENT = float(os.environ.get("FOOT_XI_MALUS_PAR_ABSENT", "0.05"))
FOOT_XI_MALUS_MAX = float(os.environ.get("FOOT_XI_MALUS_MAX", "0.25"))
# XI type = minutes pondérées des N derniers matchs de ligue (0 = saison entière)
FOOT_XI_RECENT_N = int(os.environ.get("FOOT_XI_RECENT_N", "6"))
FOOT_XI_RECENT_DECAY = float(os.environ.get("FOOT_XI_RECENT_DECAY", "0.85"))
# Ne pas maluser λ blessures si rotation calendrier probable (coupe/congestion)
FOOT_XI_MALUS_SKIP_ROTATION = _env_bool("FOOT_XI_MALUS_SKIP_ROTATION", True)
# Proxy rotation calendrier (fatigue / coupe UEFA juste après) → malus λ avant lineups H-1
FOOT_XI_ROTATION_ACTIF = _env_bool("FOOT_XI_ROTATION_ACTIF", True)
FOOT_XI_CUP_APRES_MALUS = float(os.environ.get("FOOT_XI_CUP_APRES_MALUS", "0.10"))
FOOT_XI_FATIGUE_MALUS = float(os.environ.get("FOOT_XI_FATIGUE_MALUS", "0.05"))
# Audit XI probable vs officiel → Telegram avant KO (live only)
FOOT_XI_AUDIT_ACTIF = _env_bool("FOOT_XI_AUDIT_ACTIF", True)
FOOT_XI_AUDIT_HEURES_MAX = float(os.environ.get("FOOT_XI_AUDIT_HEURES_MAX", "1.5"))
FOOT_XI_AUDIT_HEURES_MIN = float(os.environ.get("FOOT_XI_AUDIT_HEURES_MIN", "0.05"))
_cache_xi_type: dict[tuple, list[tuple[str, str]]] = {}
_cache_injuries_ids: dict[tuple[int, int], set[str]] = {}
_xi_probable_logue = False
_xi_rotation_logue = False
_xi_audit_logue = False
_FINISHED_FX = frozenset({"FT", "AET", "PEN", "AWD", "WO"})

# Alerte monitoring API down (Telegram only — n'influence ni EV ni Kelly)
FOOT_API_ALERT = _env_bool("FOOT_API_ALERT", True)
FOOT_API_ALERT_SEUIL = int(os.environ.get("FOOT_API_ALERT_SEUIL", "3"))
FOOT_API_ALERT_COOLDOWN_H = float(os.environ.get("FOOT_API_ALERT_COOLDOWN_H", "6"))
_echecs_api_consecutifs: dict[str, int] = {}
_dernier_alerte_api: dict[str, datetime] = {}

_API_SOURCE_LABELS = {
    "football": "API-Football",
    "odds": "Odds API (Pinnacle)",
}


def _recharger_calib_ah():
    global _CALIB_AH_STORE
    _CALIB_AH_STORE = load_calibration_ah(FOOT_CALIB_AH_FILE) if FOOT_CALIB_AH else {}
    return _CALIB_AH_STORE

# n_prior / ρ fallback / demi-vies : foot_params.py (+ foot_params_tuned.json via backtest --tune)

# Ligues confirmées sans xG via auto-détection (voir detecter_ligues_sans_xg).
# Ce set est peuplé dynamiquement au démarrage — les valeurs ci-dessous sont
# des valeurs initiales conservatrices, remplacées dès le premier scan.
LIGUES_SANS_XG = {
    113,  # Allsvenskan  → testé : expected_goals null
    136,  # Serie B      → à confirmer via auto-détection
    203,  # Süper Lig    → à confirmer via auto-détection
    # 71  Brésil         → CONFIRMÉ xG ✅ (29/06/2026)
    # 103 Eliteserien    → CONFIRMÉ xG ✅ (29/06/2026)
    # 253 MLS            → CONFIRMÉ xG ✅ (29/06/2026)
}

async def _fixture_a_expected_goals(session, fixture_id: int) -> bool:
    """True si /fixtures/statistics contient un expected_goals numérique pour ce match."""
    stats = await fetch_async(
        session, f"{URL_FOOTBALL}/fixtures/statistics?fixture={fixture_id}", HEADERS_FB
    )
    if not stats or not stats.get("response"):
        return False
    for team_stat in stats["response"]:
        xg_raw = next(
            (s["value"] for s in (team_stat.get("statistics") or []) if s.get("type") == "expected_goals"),
            None,
        )
        try:
            if xg_raw not in (None, "null", "", "None") and float(xg_raw) >= 0:
                return True
        except (TypeError, ValueError):
            pass
    return False


async def _fixtures_ft_last(session, ligue_id: int, saison: int, n: int = 3) -> list:
    url = f"{URL_FOOTBALL}/fixtures?league={ligue_id}&season={saison}&last={n}&status=FT"
    data = await fetch_async(session, url, HEADERS_FB)
    return list((data or {}).get("response") or [])


async def detecter_ligues_sans_xg(session):
    """
    Détecte quelles ligues ont des xG réels dans API-Football.

    - Teste jusqu'à 3 matchs FT de la saison courante, puis 3 de N-1 si besoin
      (évite le faux négatif « 1 match sans Opta ⇒ ligue entière sans xG »).
    - Aucun fixture trouvé (intersaison) ⇒ indéterminé : on NE marque PAS
      la ligue comme sans xG (le moteur tentera quand même les stats).
    - Cache : positifs 30 j ; négatifs retestés à chaque passage (pas figés).
    """
    global LIGUES_SANS_XG
    log_info("🔬 Détection automatique de la couverture xG par ligue...")
    maintenant = datetime.now().isoformat()
    seuil_retest_ok = (datetime.now() - timedelta(days=30)).isoformat()
    nouvelles_sans_xg = set()

    for ligue in CHAMPIONNATS:
        ligue_id = ligue["id"]

        async with db_lock:
            async with db_conn.execute(
                "SELECT a_xg, teste_le FROM xg_couverture_ligue WHERE ligue_id=?",
                (ligue_id,),
            ) as cursor:
                row = await cursor.fetchone()

        # Positif récent → confiance ; négatif → toujours retester (faux négatifs)
        if row and row[0] == 1 and row[1] and row[1] > seuil_retest_ok:
            continue

        saison = obtenir_saison_api(ligue["nom"])
        fixtures_n = await _fixtures_ft_last(session, ligue_id, saison, n=3)
        fixtures_prev = await _fixtures_ft_last(session, ligue_id, saison - 1, n=3)

        if not fixtures_n and not fixtures_prev:
            log_info(
                f"  ⚠️ {ligue['nom']} : aucun match FT (saison {saison}/{saison - 1}) "
                f"— couverture xG indéterminée (on tentera les stats, pas de ban)."
            )
            # Ne pas écrire a_xg=0 : éviter un faux « sans xG » figé en intersaison
            continue

        a_xg = False
        fixture_ok = None
        saison_ok = None
        testes = 0

        for label, fixtures, saison_fx in (
            ("N", fixtures_n, saison),
            ("N-1", fixtures_prev, saison - 1),
        ):
            if a_xg:
                break
            if not fixtures:
                continue
            for item in fixtures:
                fx = item.get("fixture") or {}
                fid = fx.get("id")
                if not fid:
                    continue
                testes += 1
                if await _fixture_a_expected_goals(session, int(fid)):
                    a_xg = True
                    fixture_ok = int(fid)
                    saison_ok = saison_fx
                    break
            if a_xg:
                break
            log_info(
                f"  {ligue['nom']} : {len(fixtures)} match(s) saison {saison_fx} "
                f"sans expected_goals"
                + (" → fallback N-1…" if label == "N" and fixtures_prev else "")
            )

        if a_xg:
            log_info(
                f"  {ligue['nom']} (fixture {fixture_ok}, saison {saison_ok}, "
                f"{testes} testé(s)) → ✅ xG disponibles"
            )
        else:
            log_info(
                f"  {ligue['nom']} ({testes} match(s) testés, saisons "
                f"{saison}/{saison - 1}) → ❌ pas de xG"
            )
            nouvelles_sans_xg.add(ligue_id)

        async with db_lock:
            await db_conn.execute(
                "INSERT OR REPLACE INTO xg_couverture_ligue VALUES (?, ?, ?)",
                (ligue_id, int(a_xg), maintenant),
            )
            await db_conn.commit()

    LIGUES_SANS_XG = nouvelles_sans_xg
    log_info(f"🔬 Couverture xG détectée. Ligues sans xG : {LIGUES_SANS_XG}")

# ρ dynamique (MLE saison) prioritaire sur get_rho_fallback() — voir generer_matrice_dixon().
RHO_DYNAMIQUE: dict[tuple, float] = {}  # clé = (ligue_id, saison)

# Paramètres Dixon-Coles complets par équipe — estimés conjointement par MLE
# Clé = (ligue_id, saison) → {'gamma': float, 'rho': float,
#                              'teams': {team_id: {'attack': float, 'defense': float}}}
DC_PARAMS: dict[tuple, dict] = {}

async def estimer_parametres_dc_complet(ligue_id: int, saison: int,
                                         mu_h: float, mu_a: float) -> dict | None:
    """
    Estimation MLE jointe des paramètres Dixon-Coles complets par équipe.

    Modèle multiplicatif (log-espace) :
        λ_home = exp(a_home + d_away + γ)   a = log-attaque, d = log-défense
        λ_away = exp(a_away + d_home)
    Contrainte d'identification (soft penalty) : Σ a_i = 0

    Pondération temporelle (demi-vie 90 jours) + saison précédente à poids 0.5.
    Actif dès 40 matchs avec IDs d'équipes ET ≥ 4 matchs par équipe.
    Résultat stocké dans DC_PARAMS et en base dc_params.
    """
    async with db_lock:
        async with db_conn.execute(
            "SELECT id_match, buts_dom, buts_ext, team_dom_id, team_ext_id, match_date "
            "FROM scores_matchs WHERE ligue_id=? AND saison=?",
            (ligue_id, saison)
        ) as cursor:
            rows_curr = await cursor.fetchall()
        async with db_conn.execute(
            "SELECT id_match, buts_dom, buts_ext, team_dom_id, team_ext_id, match_date "
            "FROM scores_matchs WHERE ligue_id=? AND saison=?",
            (ligue_id, saison - 1)
        ) as cursor:
            rows_prev = await cursor.fetchall()

    valid_curr = [(d, e, h, a, md) for _, d, e, h, a, md in rows_curr if h and a]
    valid_prev = [(d, e, h, a, md) for _, d, e, h, a, md in rows_prev if h and a]

    if len(valid_curr) < 40:
        return None

    # Construire l'index des équipes avec assez de données
    team_counts: dict[int, int] = {}
    for _, _, h, a, _ in valid_curr:
        team_counts[h] = team_counts.get(h, 0) + 1
        team_counts[a] = team_counts.get(a, 0) + 1
    eligible = {t for t, c in team_counts.items() if c >= 4}
    if len(eligible) < 8:
        return None

    teams = sorted(eligible)
    N = len(teams)
    idx = {t: i for i, t in enumerate(teams)}

    # Pondération temporelle (demi-vie configurable via foot_params)
    now_ts = datetime.now(timezone.utc)
    HALF_LIFE_DAYS = get_dc_half_life_days(ligue_id)
    decay = np.log(2) / HALF_LIFE_DAYS

    def weight(match_date_str: str | None, base_w: float) -> float:
        if not match_date_str:
            return base_w
        try:
            dt = datetime.fromisoformat(match_date_str.replace('Z', '+00:00'))
            days_ago = max(0, (now_ts - dt).total_seconds() / 86400)
            return base_w * np.exp(-decay * days_ago)
        except Exception:
            return base_w

    all_matches = []
    for d, e, h, a, md in valid_curr:
        if h in idx and a in idx:
            all_matches.append((int(d), int(e), idx[h], idx[a], weight(md, 1.0)))
    for d, e, h, a, md in valid_prev:
        if h in idx and a in idx:
            all_matches.append((int(d), int(e), idx[h], idx[a], weight(md, 0.5)))

    if len(all_matches) < 40:
        return None

    # Cache factorielles
    max_g = max(max(d, e) for d, e, _, _, _ in all_matches)
    log_fact = np.zeros(max_g + 2)
    for k in range(1, max_g + 2):
        log_fact[k] = log_fact[k - 1] + np.log(k)

    def neg_ll(x: np.ndarray) -> float:
        log_a = x[:N]
        log_d = x[N:2 * N]
        log_g = x[2 * N]        # log(home_advantage)
        rho   = float(np.clip(x[2 * N + 1], -0.40, -0.001))

        # Soft identification penalty : Σ log_a = 0
        pen = (float(np.sum(log_a))) ** 2 * 15.0

        ll = 0.0
        for gh, ga, hi, ai, w in all_matches:
            lh = float(np.clip(np.exp(log_a[hi] + log_d[ai] + log_g), 0.1, 12.0))
            la = float(np.clip(np.exp(log_a[ai] + log_d[hi]),          0.1, 12.0))

            ll += w * (gh * np.log(lh) - lh - float(log_fact[gh]))
            ll += w * (ga * np.log(la) - la - float(log_fact[ga]))

            if gh == 0 and ga == 0: tau = max(1e-9, 1.0 - lh * la * rho)
            elif gh == 1 and ga == 0: tau = max(1e-9, 1.0 + la * rho)
            elif gh == 0 and ga == 1: tau = max(1e-9, 1.0 + lh * rho)
            elif gh == 1 and ga == 1: tau = max(1e-9, 1.0 - rho)
            else: tau = 1.0
            ll += w * np.log(tau)

        return -(ll - pen)

    x0 = np.zeros(2 * N + 2)
    x0[2 * N]     = np.log(max(0.5, mu_h))   # home advantage ≈ mu_h
    x0[2 * N + 1] = -0.13                     # rho initial typique

    bounds = ([(-2.5, 2.5)] * N +   # log_attack
              [(-2.5, 2.5)] * N +   # log_defense
              [(-0.5, 0.5)]  +      # log_home_adv
              [(-0.40, -0.001)])     # rho

    try:
        res = await asyncio.to_thread(
            minimize, neg_ll, x0, method='L-BFGS-B', bounds=bounds,
            options={'maxiter': 1500, 'ftol': 1e-8},
        )
    except Exception as e:
        logging.warning(f"[DC MLE] ligue={ligue_id} saison={saison} erreur scipy : {e}")
        return None
    if not res.success:
        logging.warning(f"[DC MLE] ligue={ligue_id} saison={saison} non convergé : {res.message}")
        return None

    x = res.x
    rho   = float(np.clip(x[2 * N + 1], -0.40, -0.001))
    log_a, log_d, gamma = fmc.normaliser_dc(x[:N], x[N:2 * N], x[2 * N])

    params: dict = {
        'gamma': gamma,
        'rho': rho,
        'teams': {
            team_id: {
                'attack':  float(np.exp(log_a[i])),
                'defense': float(np.exp(log_d[i]))
            }
            for i, team_id in enumerate(teams)
        }
    }

    # Persistance en base
    computed_at = datetime.now().isoformat()
    async with db_lock:
        await db_conn.executemany(
            "INSERT OR REPLACE INTO dc_params "
            "(ligue_id, saison, team_id, attack, defense, home_adv, rho, computed_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(ligue_id, saison, tid,
              params['teams'][tid]['attack'], params['teams'][tid]['defense'],
              gamma, rho, computed_at)
             for tid in params['teams']]
        )
        await db_conn.commit()

    logging.info(f"[DC MLE] ligue={ligue_id} saison={saison} N={N} "
                 f"matchs={len([m for m in all_matches if m[4] > 0.4])} "
                 f"γ={gamma:.3f} ρ={rho:.4f}")
    return params


NAME_MAPPING = {
    # ============================================================
    # 🇫🇷 LIGUE 1 — API-Football utilise les noms officiels complets
    # ============================================================
    "Paris Saint-Germain":      "Paris Saint Germain",
    "Olympique Lyonnais":       "Lyon",
    "Olympique de Marseille":   "Marseille",
    "Stade Rennais FC":         "Rennes",
    "Stade Rennais":            "Rennes",
    "Stade de Reims":           "Reims",
    "AS Monaco":                "Monaco",
    "OGC Nice":                 "Nice",
    "RC Lens":                  "Lens",
    "Lille OSC":                "Lille",
    "FC Nantes":                "Nantes",
    "RC Strasbourg Alsace":     "Strasbourg",
    "RC Strasbourg":            "Strasbourg",
    "Montpellier HSC":          "Montpellier",
    "Stade Brestois 29":        "Brest",
    "FC Lorient":               "Lorient",
    "AJ Auxerre":               "Auxerre",
    "AC Ajaccio":               "Ajaccio",
    "Toulouse FC":              "Toulouse",
    "Le Havre AC":              "Le Havre",
    "Girondins de Bordeaux":    "Bordeaux",
    "Angers SCO":               "Angers",
    "AS Saint-Étienne":         "Saint-Etienne",
    "AS Saint-Etienne":         "Saint-Etienne",

    # ============================================================
    # 🇪🇸 LA LIGA — Noms officiels espagnols vs noms anglais Odds API
    # ============================================================
    "Athletic Club":            "Athletic Bilbao",
    "Atlético Madrid":          "Atletico Madrid",
    "Atletico Madrid":          "Atletico Madrid",
    "Deportivo Alavés":         "Alaves",
    "Cádiz CF":                 "Cadiz",
    "Granada CF":               "Granada",
    "UD Almería":               "Almeria",
    "RC Celta":                 "Celta Vigo",
    "RCD Espanyol":             "Espanyol",
    "RCD Mallorca":             "Mallorca",
    "Getafe CF":                "Getafe",
    "CA Osasuna":               "Osasuna",
    "Real Betis Balompié":      "Real Betis",
    "Sevilla FC":               "Sevilla",
    "Valencia CF":              "Valencia",
    "Real Valladolid":          "Valladolid",
    "Girona FC":                "Girona",
    "UD Las Palmas":            "Las Palmas",
    "CD Leganés":               "Leganes",
    "Real Sociedad":            "Real Sociedad",
    "Real Sociedad B":          "Real Sociedad II",
    "Villarreal CF":            "Villarreal",
    "Athletic Club de Bilbao":  "Athletic Bilbao",

    # ============================================================
    # 🇩🇪 BUNDESLIGA — Préfixes numérotés et umlauts
    # ============================================================
    "FC Bayern München":        "Bayern Munich",
    "Bayern München":           "Bayern Munich",
    "1. FC Köln":               "FC Koeln",
    "Borussia Mönchengladbach": "Borussia Monchengladbach",
    "TSG Hoffenheim":           "Hoffenheim",
    "TSG 1899 Hoffenheim":      "Hoffenheim",
    "SC Freiburg":              "Freiburg",
    "Sport-Club Freiburg":      "Freiburg",
    "VfB Stuttgart":            "Stuttgart",
    "1. FSV Mainz 05":          "Mainz",
    "FSV Mainz 05":             "Mainz",
    "FC Augsburg":              "Augsburg",
    "SV Werder Bremen":         "Werder Bremen",
    "VfL Wolfsburg":            "Wolfsburg",
    "VfL Bochum 1848":          "Bochum",
    "Hertha BSC":               "Hertha Berlin",
    "1. FC Union Berlin":       "Union Berlin",
    "FC Union Berlin":          "Union Berlin",
    "1. FC Heidenheim 1846":    "Heidenheim",
    "1. FC Heidenheim":         "Heidenheim",
    "FC St. Pauli":             "St. Pauli",
    "SV Darmstadt 98":          "Darmstadt 98",
    "Holstein Kiel":            "Holstein Kiel",

    # ============================================================
    # 🇮🇹 SERIE A & SERIE B — Noms officiels italiens
    # ============================================================
    "Inter":                    "Inter Milan",
    "AC Milan":                 "AC Milan",
    "AS Roma":                  "Roma",
    "SS Lazio":                 "Lazio",
    "ACF Fiorentina":           "Fiorentina",
    "Atalanta BC":              "Atalanta",
    "Hellas Verona":            "Verona",
    "Torino FC":                "Torino",
    "Bologna FC 1909":          "Bologna",
    "Genoa CFC":                "Genoa",
    "US Sassuolo Calcio":       "Sassuolo",
    "Udinese Calcio":           "Udinese",
    "Cagliari Calcio":          "Cagliari",
    "Empoli FC":                "Empoli",
    "US Lecce":                 "Lecce",
    "Parma Calcio 1913":        "Parma",
    "Como 1907":                "Como",
    "Venezia FC":               "Venezia",
    "US Salernitana 1919":      "Salernitana",
    "US Salernitana":           "Salernitana",
    "Frosinone Calcio":         "Frosinone",
    "US Cremonese":             "Cremonese",
    "AC Pisa 1909":             "Pisa",
    "Brescia Calcio":           "Brescia",
    "Spezia Calcio":            "Spezia",
    "SSC Bari":                 "Bari",
    "UC Sampdoria":             "Sampdoria",
    "Modena FC 2018":           "Modena",
    "Modena FC":                "Modena",

    # ============================================================
    # 🏴󠁧󠁢󠁥󠁮󠁧󠁿 PREMIER LEAGUE & CHAMPIONSHIP
    # ============================================================
    "Manchester United":        "Manchester United",
    "Manchester City":          "Manchester City",
    "Tottenham Hotspur":        "Tottenham Hotspur",
    "Wolverhampton Wanderers":  "Wolverhampton",
    "Nottingham Forest":        "Nottingham Forest",
    "Nottm Forest":             "Nottingham Forest",
    "Brighton & Hove Albion":   "Brighton",
    "West Ham United":          "West Ham",
    "Newcastle United":         "Newcastle",
    "Sheffield United":         "Sheffield United",
    "Sheff Utd":                "Sheffield United",
    "Sheffield Wednesday":      "Sheffield Wednesday",
    "Sheff Wed":                "Sheffield Wednesday",
    "Queens Park Rangers":      "QPR",
    "Leeds United":             "Leeds",
    "West Bromwich Albion":     "West Brom",
    "Swansea City":             "Swansea",
    "Luton Town":               "Luton",
    "Hull City":                "Hull",
    "Middlesbrough":            "Middlesbrough",
    "Coventry City":            "Coventry",
    "Sunderland":               "Sunderland",
    "Plymouth Argyle":          "Plymouth",
    "Bristol City":             "Bristol City",
    "Watford":                  "Watford",
    "Norwich City":             "Norwich",
    "Stoke City":               "Stoke",
    "Blackburn Rovers":         "Blackburn",
    "Preston North End":        "Preston",
    "Burnley FC":               "Burnley",

    # ============================================================
    # 🇳🇱 EREDIVISIE
    # ============================================================
    "AFC Ajax":                 "Ajax",
    "PSV Eindhoven":            "PSV",
    "AZ Alkmaar":               "AZ",
    "FC Utrecht":               "Utrecht",
    "FC Twente":                "Twente",
    "SC Heerenveen":            "Heerenveen",
    "PEC Zwolle":               "PEC Zwolle",
    "Go Ahead Eagles":          "Go Ahead Eagles",
    "FC Emmen":                 "Emmen",
    "Almere City FC":           "Almere City",
    "FC Groningen":             "Groningen",
    "Sparta Rotterdam":         "Sparta Rotterdam",
    "RKC Waalwijk":             "RKC Waalwijk",
    "NEC Nijmegen":             "NEC",
    "NEC":                      "NEC Nijmegen",

    # ============================================================
    # 🇵🇹 PRIMEIRA LIGA
    # ============================================================
    "SL Benfica":               "Benfica",
    "FC Porto":                 "Porto",
    "Sporting CP":              "Sporting CP",
    "SC Braga":                 "Braga",
    "Vitória SC":               "Vitoria Guimaraes",
    "Vitoria SC":               "Vitoria Guimaraes",
    "Gil Vicente FC":           "Gil Vicente",
    "Boavista FC":              "Boavista",
    "CD Santa Clara":           "Santa Clara",
    "Moreirense FC":            "Moreirense",
    "GD Estoril Praia":         "Estoril",
    "GD Chaves":                "Chaves",
    "Casa Pia AC":              "Casa Pia",
    "FC Famalicao":             "Famalicao",
    "CD Famalicão":             "Famalicao",
    "Rio Ave FC":               "Rio Ave",
    "SC Farense":               "Farense",
    "CF Arouca":                "Arouca",
    "CD Nacional":              "Nacional",

    # ============================================================
    # 🇹🇷 SÜPER LIG
    # ============================================================
    "Galatasaray SK":           "Galatasaray",
    "Fenerbahçe SK":            "Fenerbahce",
    "Fenerbahce SK":            "Fenerbahce",
    "Beşiktaş JK":              "Besiktas",
    "Besiktas JK":              "Besiktas",
    "Kasımpaşa SK":             "Kasimpasa",
    "Kasimpasa SK":             "Kasimpasa",
    "İstanbul Başakşehir FK":   "Basaksehir",
    "Istanbul Basaksehir FK":   "Basaksehir",
    "Göztepe SK":               "Goztepe",
    "Goztepe SK":               "Goztepe",
    "Yılport Samsunspor":       "Samsunspor",
    "Fatih Karagümrük SK":      "Karagumruk",
    "Fatih Karagumruk":         "Karagumruk",
    "Sivasspor":                "Sivasspor",
    "Alanyaspor":               "Alanyaspor",
    "Konyaspor":                "Konyaspor",
    "Antalyaspor":              "Antalyaspor",
    "Kayserispor":              "Kayserispor",
    "Gaziantep FK":             "Gaziantep",
    "Rizespor":                 "Rizespor",
    "Adana Demirspor":          "Adana Demirspor",
    "MKE Ankaragücü":           "Ankaragucu",

    # ============================================================
    # 🇧🇷 SÉRIE A BRÉSIL
    # ============================================================
    "Athletico Paranaense":     "Athletico-PR",
    "Atlético Paranaense":      "Athletico-PR",
    "Atlético-MG":              "Atletico Mineiro",
    "Atlético Mineiro":         "Atletico Mineiro",
    "Bragantino":               "Red Bull Bragantino",
    "Red Bull Bragantino":      "Red Bull Bragantino",
    "Grêmio":                   "Gremio",
    "Gremio":                   "Gremio",
    "São Paulo FC":             "Sao Paulo",
    "Sao Paulo":                "Sao Paulo",
    "Sport Club Corinthians Paulista": "Corinthians",
    "Sociedade Esportiva Palmeiras": "Palmeiras",
    "Club de Regatas do Flamengo": "Flamengo",
    "Fluminense FC":            "Fluminense",
    "Botafogo FR":              "Botafogo",
    "CR Vasco da Gama":         "Vasco da Gama",
    "EC Bahia":                 "Bahia",
    "Fortaleza EC":             "Fortaleza",
    "Sport Club Internacional": "Internacional",
    "Cruzeiro EC":              "Cruzeiro",
    "América Mineiro":          "America Mineiro",
    "Cuiabá EC":                "Cuiaba",
    "Goiás EC":                 "Goias",
    "Atlético Goianiense":      "Atletico Goianiense",
    "EC Juventude":             "Juventude",
    "Criciúma EC":              "Criciuma",
    "Sport Recife":             "Sport Recife",
    "Coritiba FC":              "Coritiba",
    "Ceará SC":                 "Ceara",
    "Santos FC":                "Santos",

    # ============================================================
    # 🇸🇪 ALLSVENSKAN
    # ============================================================
    "AIK Fotboll":              "AIK",
    "Malmö FF":                 "Malmo FF",
    "Djurgårdens IF":           "Djurgarden",
    "IFK Göteborg":             "IFK Goteborg",
    "BK Häcken":                "BK Hacken",
    "IFK Norrköping":           "IFK Norrkoping",
    "Mjällby AIF":              "Mjallby",
    "Halmstads BK":             "Halmstad",
    "Västerås SK":              "Vasteras SK FK",
    "Vasteras SK FK":           "Västerås SK",
    "IK Sirius FK":             "Sirius",
    "Varbergs BoIS FC":         "Varbergs BoIS",
    "GIF Sundsvall":            "Sundsvall",
    "Degerfors IF":             "Degerfors",
    "GAIS":                     "GAIS Goteborg",
    "Brommapojkarna":           "Brommapojkarna",
    "Kalmar FF":                "Kalmar",
    "Örgryte IS":               "Orgryte IS",
    "Orgryte IS":               "Örgryte IS",

    # ============================================================
    # 🇳🇴 ELITESERIEN — canonique = libellés Odds API / Pinnacle
    # ============================================================
    "FK Bodø/Glimt":            "Bodø/Glimt",
    "Bodø/Glimt":               "Bodø/Glimt",
    "Bodo/Glimt":               "Bodø/Glimt",
    "Molde FK":                 "Molde",
    "Molde":                    "Molde",
    "Rosenborg BK":             "Rosenborg",
    "Rosenborg":                "Rosenborg",
    "Brann":                    "SK Brann",
    "SK Brann":                 "SK Brann",
    "Viking":                   "Viking FK",
    "Viking FK":                "Viking FK",
    "Tromsø IL":                "Tromso",
    "IL Tromso":                "Tromso",
    "Tromso":                   "Tromso",
    "Stabæk Fotball":           "Stabaek",
    "Stabek IF":                "Stabaek",
    "Stabaek":                  "Stabaek",
    "Strømsgodset IF":          "Stromsgodset",
    "Stromsgodset":             "Stromsgodset",
    "FK Haugesund":             "Haugesund",
    "Haugesund":                "Haugesund",
    "Odd BK":                   "Odds BK",
    "ODD Ballklubb":            "Odds BK",
    "Odds BK":                  "Odds BK",
    "Sandefjord Fotball":       "Sandefjord",
    "Sandefjord":               "Sandefjord",
    "Lillestrøm SK":            "Lillestrom",
    "Lillestrom":               "Lillestrom",
    "Aalesunds FK":             "Aalesund",
    "Aalesund":                 "Aalesund",
    "Kristiansund BK":          "Kristiansund BK",
    "Sarpsborg 08 FF":          "Sarpsborg FK",
    "Sarpsborg FK":             "Sarpsborg FK",
    "Valerenga":                "Vålerenga",
    "Vålerenga":                "Vålerenga",
    "Vålerenga IF":             "Vålerenga",
    "Mjondalen":                "Mjøndalen",
    "Mjøndalen IF":             "Mjøndalen",
    "Mjøndalen":                "Mjøndalen",
    "Ham-Kam":                  "HamKam",
    "HamKam":                   "HamKam",
    "FK Jerv":                  "Jerv",
    "jerv":                     "Jerv",
    "Jerv":                     "Jerv",
    "Kongsvinger IL":           "Kongsvinger",
    "Kongsvinger":              "Kongsvinger",

    # ============================================================
    # 🇨🇭 SUPER LEAGUE — canonique ≈ Odds API / Pinnacle
    # ============================================================
    "BSC Young Boys":           "Young Boys",
    "Young Boys":               "Young Boys",
    "FC Basel 1893":            "FC Basel",
    "FC Basel":                 "FC Basel",
    "Basel":                    "FC Basel",
    "FC Zürich":                "FC Zurich",
    "FC Zurich":                "FC Zurich",
    "Grasshopper Club Zürich":  "Grasshoppers",
    "Grasshopper-Club Zürich":  "Grasshoppers",
    "Grasshoppers":             "Grasshoppers",
    "FC Lugano":                "Lugano",
    "Lugano":                   "Lugano",
    "Servette FC":              "Servette",
    "Servette":                 "Servette",
    "FC Luzern":                "FC Luzern",
    "Luzern":                   "FC Luzern",
    "Lucerne":                  "FC Luzern",
    "FC St. Gallen":            "St Gallen",
    "FC St. Gallen 1879":       "St Gallen",
    "St. Gallen":               "St Gallen",
    "St Gallen":                "St Gallen",
    "FC Sion":                  "Sion",
    "Sion":                     "Sion",
    "FC Winterthur":            "Winterthur",
    "Winterthur":               "Winterthur",
    "FC Lausanne-Sport":        "Lausanne",
    "Lausanne-Sport":           "Lausanne",
    "Lausanne":                 "Lausanne",
    "Yverdon Sport":            "Yverdon Sport",
    "Yverdon-Sport FC":         "Yverdon Sport",
    "FC Thun":                  "Thun",
    "Thun":                     "Thun",

    # ============================================================
    # 🇦🇹 BUNDESLIGA AT
    # ============================================================
    "FC Red Bull Salzburg":     "Red Bull Salzburg",
    "Red Bull Salzburg":        "Red Bull Salzburg",
    "SK Sturm Graz":            "Sturm Graz",
    "Sturm Graz":               "Sturm Graz",
    "FK Austria Wien":          "Austria Vienna",
    "Austria Wien":             "Austria Vienna",
    "Austria Vienna":           "Austria Vienna",
    "SK Rapid Wien":            "Rapid Vienna",
    "Rapid Wien":               "Rapid Vienna",
    "Rapid Vienna":             "Rapid Vienna",
    "LASK Linz":                "Lask Linz",
    "LASK":                     "Lask Linz",
    "Wolfsberger AC":           "Wolfsberger AC",
    "WSG Tirol":                "WSG Wattens",
    "WSG Swarovski Tirol":      "WSG Wattens",
    "SCR Altach":               "SCR Altach",
    "TSV Hartberg":             "Hartberg",
    "Grazer AK":                "Grazer AK",
    "Blau-Weiß Linz":           "BW Linz",
    "FC BW Linz":               "BW Linz",

    # ============================================================
    # 🇩🇰 SUPERLIGA
    # ============================================================
    "FC København":             "FC Copenhagen",
    "FC Copenhagen":            "FC Copenhagen",
    "København":                "FC Copenhagen",
    "FC Midtjylland":           "Midtjylland",
    "Midtjylland":              "Midtjylland",
    "Brøndby IF":               "Brondby",
    "Brondby":                  "Brondby",
    "AGF Aarhus":               "Aarhus",
    "Aarhus GF":                "Aarhus",
    "Aarhus":                   "Aarhus",
    "Silkeborg IF":             "Silkeborg",
    "Silkeborg":                "Silkeborg",
    "Viborg FF":                "Viborg",
    "Viborg":                   "Viborg",
    "Randers FC":               "Randers FC",
    "Randers":                  "Randers FC",
    "Nordsjælland":             "FC Nordsjaelland",
    "FC Nordsjælland":          "FC Nordsjaelland",
    "FC Nordsjaelland":         "FC Nordsjaelland",
    "Aalborg BK":               "Aalborg",
    "AaB":                      "Aalborg",
    "Lyngby BK":                "Lyngby",
    "Lyngby":                   "Lyngby",
    "SønderjyskE":              "Sonderjyske",
    "Sonderjyske":              "Sonderjyske",
    "Vejle BK":                 "Vejle",
    "Vejle":                    "Vejle",

    # ============================================================
    # 🏴󠁧󠁢󠁳󠁣󠁴󠁿 PREMIERSHIP
    # ============================================================
    "Celtic FC":                "Celtic",
    "Celtic":                   "Celtic",
    "Rangers FC":               "Rangers",
    "Rangers":                  "Rangers",
    "Aberdeen FC":              "Aberdeen",
    "Aberdeen":                 "Aberdeen",
    "Heart of Midlothian":      "Hearts",
    "Hearts":                   "Hearts",
    "Hibernian FC":             "Hibernian",
    "Hibernian":                "Hibernian",
    "Motherwell FC":            "Motherwell",
    "Motherwell":               "Motherwell",
    "Kilmarnock FC":            "Kilmarnock",
    "Kilmarnock":               "Kilmarnock",
    "St. Mirren":               "St Mirren",
    "St Mirren":                "St Mirren",
    "Dundee United":            "Dundee Utd",
    "Dundee Utd":               "Dundee Utd",
    "Dundee FC":                "Dundee",
    "Dundee":                   "Dundee",
    "Ross County FC":           "Ross County",
    "Ross County":              "Ross County",
    "St. Johnstone FC":         "St Johnstone",
    "St Johnstone":             "St Johnstone",
    "Livingston FC":            "Livingston",
    "Livingston":               "Livingston",

    # ============================================================
    # 🇵🇱 EKSTRAKLASA
    # ============================================================
    "Legia Warszawa":           "Legia Warsaw",
    "Legia Warsaw":             "Legia Warsaw",
    "Lech Poznań":              "Lech Poznan",
    "Lech Poznan":              "Lech Poznan",
    "Jagiellonia Białystok":    "Jagiellonia",
    "Jagiellonia":              "Jagiellonia",
    "Raków Częstochowa":        "Raków Częstochowa",
    "Rakow Czestochowa":        "Raków Częstochowa",
    "Pogoń Szczecin":           "Pogon Szczecin",
    "Pogon Szczecin":           "Pogon Szczecin",
    "Śląsk Wrocław":            "Slask Wroclaw",
    "Slask Wroclaw":            "Slask Wroclaw",
    "Górnik Zabrze":            "Gornik Zabrze",
    "Gornik Zabrze":            "Gornik Zabrze",
    "Cracovia Kraków":          "Cracovia",
    "Cracovia":                 "Cracovia",
    "Wisła Kraków":             "Wisla Krakow",
    "Wisla Krakow":             "Wisla Krakow",
    "Zagłębie Lubin":           "Zaglebie Lubin",
    "Zaglebie Lubin":           "Zaglebie Lubin",
    "Piast Gliwice":            "Piast Gliwice",
    "Widzew Łódź":              "Widzew Lodz",
    "Widzew Lodz":              "Widzew Lodz",
    "Korona Kielce":            "Korona Kielce",
    "Stal Mielec":              "Stal Mielec",
    "Puszcza Niepołomice":      "Puszcza Niepolomice",
    "Lechia Gdańsk":            "Lechia Gdansk",
    "Lechia Gdansk":            "Lechia Gdansk",
    "Motor Lublin":             "Motor Lublin",

    # ============================================================
    # 🇫🇷 LIGUE 2 — compléments (L1 déjà mappé)
    # ============================================================
    "FC Metz":                  "Metz",
    "Metz":                     "Metz",
    "SM Caen":                  "Caen",
    "Caen":                     "Caen",
    "Grenoble Foot 38":         "Grenoble",
    "Grenoble":                 "Grenoble",
    "Amiens SC":                "Amiens",
    "Amiens":                   "Amiens",
    "Pau FC":                   "Pau",
    "Pau":                      "Pau",
    "USL Dunkerque":            "Dunkerque",
    "Dunkerque":                "Dunkerque",
    "ESTAC Troyes":             "Troyes",
    "Troyes":                   "Troyes",
    "Rodez AF":                 "Rodez",
    "Rodez":                    "Rodez",
    "FC Annecy":                "Annecy",
    "Annecy":                   "Annecy",
    "SC Bastia":                "Bastia",
    "Bastia":                   "Bastia",
    "Paris FC":                 "Paris FC",
    "EA Guingamp":              "Guingamp",
    "Guingamp":                 "Guingamp",
    "Stade Lavallois":          "Laval",
    "Laval":                    "Laval",
    "Red Star FC":              "Red Star",
    "Red Star":                 "Red Star",
    "Clermont Foot 63":         "Clermont",
    "Clermont":                 "Clermont",

    # ============================================================
    # 🇩🇪 BUNDESLIGA 2
    # ============================================================
    "Hamburger SV":             "Hamburg",
    "Hamburg":                  "Hamburg",
    "1. FC Kaiserslautern":     "Kaiserslautern",
    "Kaiserslautern":           "Kaiserslautern",
    "Fortuna Düsseldorf":       "Fortuna Dusseldorf",
    "Fortuna Dusseldorf":       "Fortuna Dusseldorf",
    "FC Schalke 04":            "Schalke 04",
    "Schalke 04":               "Schalke 04",
    "Hertha BSC":               "Hertha Berlin",
    "Hertha Berlin":            "Hertha Berlin",
    "Hannover 96":              "Hannover 96",
    "Holstein Kiel":            "Holstein Kiel",
    "SV Darmstadt 98":          "Darmstadt",
    "Darmstadt":                "Darmstadt",
    "Karlsruher SC":            "Karlsruher SC",
    "1. FC Magdeburg":          "Magdeburg",
    "Magdeburg":                "Magdeburg",
    "FC St. Pauli":             "St Pauli",
    "St. Pauli":                "St Pauli",
    "St Pauli":                 "St Pauli",
    "SpVgg Greuther Fürth":     "Greuther Furth",
    "Greuther Furth":           "Greuther Furth",
    "Eintracht Braunschweig":   "Braunschweig",
    "SC Paderborn 07":          "Paderborn",
    "Paderborn":                "Paderborn",
    "1. FC Nürnberg":           "Nurnberg",
    "Nurnberg":                 "Nurnberg",
    "SSV Ulm 1846":             "Ulm",
    "Ulm":                      "Ulm",
    "Preußen Münster":          "Preussen Munster",
    "Preussen Munster":         "Preussen Munster",
    "SV Elversberg":            "Elversberg",
    "Elversberg":               "Elversberg",
    "FC Cologne":               "FC Koeln",

    # ============================================================
    # 🇸🇦 PRO LEAGUE
    # ============================================================
    "Al-Hilal Saudi FC":        "Al Hilal",
    "Al Hilal":                 "Al Hilal",
    "Al-Nassr":                 "Al Nassr",
    "Al Nassr":                 "Al Nassr",
    "Al-Ittihad FC":            "Al Ittihad",
    "Al Ittihad":               "Al Ittihad",
    "Al-Ahli Saudi FC":         "Al Ahli",
    "Al Ahli":                  "Al Ahli",
    "Al-Ettifaq FC":            "Al Ettifaq",
    "Al Ettifaq":               "Al Ettifaq",
    "Al-Shabab":                "Al Shabab",
    "Al Shabab":                "Al Shabab",
    "Al-Fateh SC":              "Al Fateh",
    "Al Fateh":                 "Al Fateh",
    "Al-Taawoun FC":            "Al Taawon",
    "Al Taawon":                "Al Taawon",
    "Al-Raed FC":               "Al Raed",
    "Al Raed":                  "Al Raed",
    "Damac FC":                 "Damac",
    "Damac":                    "Damac",
    "Al-Fayha FC":              "Al Feiha",
    "Al Feiha":                 "Al Feiha",
    "Al-Khaleej Saihat":        "Al Khaleej",
    "Al Khaleej":               "Al Khaleej",
    "Al-Okhdood Club":          "Al Okhdood",
    "Al Okhdood":               "Al Okhdood",
    "Al-Riyadh SC":             "Al Riyadh",
    "Al Riyadh":                "Al Riyadh",
    "Al-Kholood":               "Al Kholood",
    "Al Kholood":               "Al Kholood",
    "Al-Qadsiah FC":            "Al Qadsiah",
    "Al Qadsiah":               "Al Qadsiah",
    "Al-Wehda FC":              "Al Wehda",
    "Al Wehda":                 "Al Wehda",
    "NEOM SC":                  "NEOM",
    "NEOM":                     "NEOM",

    # ============================================================
    # 🇧🇪 JUPILER PRO LEAGUE — canonique = libellés Odds API / Pinnacle
    # ============================================================
    # Noms API-Football
    "Antwerp":                  "Royal Antwerp",
    "Union St. Gilloise":       "Union Saint-Gilloise",
    "OH Leuven":                "Leuven",
    "Cercle Brugge":            "Cercle Brugge KSV",
    "Zulte Waregem":            "SV Zulte-Waregem",
    "St. Truiden":              "Sint Truiden",
    "KVC Westerlo":             "Westerlo",
    "Club Brugge KV":           "Club Brugge",
    "KV Mechelen":              "KV Mechelen",
    "Anderlecht":               "Anderlecht",
    "Genk":                     "Genk",
    "Gent":                     "Gent",
    "Charleroi":                "Charleroi",
    "Standard Liege":           "Standard Liege",
    "Standard Liège":           "Standard Liege",
    "Dender":                   "Dender",
    "AS Eupen":                 "Eupen",
    "Kortrijk":                 "Kortrijk",
    "Beerschot VA":             "Beerschot",
    "RWDM":                     "RWDM",
    "RAAL La Louvière":         "RAAL La Louvière",
    "RAAL La Louviere":         "RAAL La Louvière",
    "Liège":                    "RFC Liege",
    "Liege":                    "RFC Liege",
    # Variantes Odds API / bookmakers
    "RSC Anderlecht":           "Anderlecht",
    "KAA Gent":                 "Gent",
    "Standard de Liège":        "Standard Liege",
    "KRC Genk":                 "Genk",
    "Royal Antwerp FC":         "Royal Antwerp",
    "Royale Union Saint-Gilloise": "Union Saint-Gilloise",
    "Union Saint Gilloise":     "Union Saint-Gilloise",
    "R. Charleroi SC":          "Charleroi",
    "Sporting Charleroi":       "Charleroi",
    "Cercle Brugge KSV":        "Cercle Brugge KSV",
    "Sint-Truidense VV":        "Sint Truiden",
    "KV Kortrijk":              "Kortrijk",
    "K. Beerschot VA":          "Beerschot",
    "Beerschot VA":             "Beerschot",
    "KAS Eupen":                "Eupen",
    "Oud-Heverlee Leuven":      "Leuven",
    "OHL Leuven":               "Leuven",
    "Westerlo":                 "Westerlo",
    "RWDM Brussels FC":         "RWDM",
    "SV Zulte-Waregem":         "SV Zulte-Waregem",
    "Sint Truiden":             "Sint Truiden",
    "FC Verbroedering Dender Eendracht Halle": "Dender",
    "FCV Dender EH":            "Dender",
    "K. Beerschot AC":          "Beerschot",
    "Lommel United":            "Lommel United",
    "Patro Eisden":             "Patro Eisden",

    # ============================================================
    # 🇪🇸 LALIGA 2
    # ============================================================
    "SD Huesca":                "Huesca",
    "Real Oviedo":              "Oviedo",
    "Sporting Gijón":           "Sporting Gijon",
    "Sporting de Gijón":        "Sporting Gijon",
    "Real Zaragoza":            "Zaragoza",
    "SD Eibar":                 "Eibar",
    "Málaga CF":                "Malaga",
    "Racing Club de Santander": "Racing Santander",
    "Burgos CF":                "Burgos",
    "Elche CF":                 "Elche",
    "Levante UD":               "Levante",
    "UD Almería":               "Almeria",
    "Albacete Balompié":        "Albacete",
    "FC Cartagena":             "Cartagena",
    "CD Eldense":               "Eldense",
    "Córdoba CF":               "Cordoba",
    "CD Tenerife":              "Tenerife",

    # ============================================================
    # 🇺🇸 MLS
    # ============================================================
    "Inter Miami CF":           "Inter Miami",
    "LA Galaxy":                "Los Angeles Galaxy",
    "LAFC":                     "Los Angeles FC",
    "New York Red Bulls":       "NY Red Bulls",
    "New York City FC":         "New York City FC",
    "NYCFC":                    "New York City FC",
    "Seattle Sounders FC":      "Seattle Sounders",
    "Portland Timbers":         "Portland Timbers",
    "Atlanta United FC":        "Atlanta United",
    "Columbus Crew":            "Columbus Crew",
    "FC Cincinnati":            "FC Cincinnati",
    "Orlando City SC":          "Orlando City",
    "FC Dallas":                "FC Dallas",
    "Toronto FC":               "Toronto FC",
    "CF Montréal":              "CF Montreal",
    "New England Revolution":   "New England Revolution",
    "Philadelphia Union":       "Philadelphia Union",
    "D.C. United":              "DC United",
    "Colorado Rapids":          "Colorado Rapids",
    "Houston Dynamo FC":        "Houston Dynamo",
    "Minnesota United FC":      "Minnesota United",
    "Austin FC":                "Austin FC",
    "Nashville SC":             "Nashville SC",
    "Charlotte FC":             "Charlotte FC",
    "St. Louis City SC":        "St. Louis City",
    "San Jose Earthquakes":     "San Jose Earthquakes",
    "Vancouver Whitecaps FC":   "Vancouver Whitecaps",
    "Real Salt Lake":           "Real Salt Lake",
    "Sporting Kansas City":     "Sporting Kansas City",
    "Chicago Fire FC":          "Chicago Fire",
    "Los Angeles FC":           "Los Angeles FC",
}

STADES_GPS = {
    # --- 🇫🇷 LIGUE 1 (ID: 61) ---
    85: (48.8414, 2.2530),   # PSG (Parc des Princes)
    81: (43.2698, 5.3959),   # Marseille (Vélodrome)
    80: (45.7653, 4.9819),   # Lyon (Groupama Stadium)
    79: (48.1147, -1.7034),  # Rennes (Roazhon Park)
    82: (43.7057, 7.2458),   # Nice (Allianz Riviera)
    84: (44.8285, -0.5616),  # Bordeaux (Matmut Atlantique)
    91: (43.7276, 7.4155),   # Monaco (Stade Louis II)
    94: (47.7485, -3.3695),  # Lorient (Stade du Moustoir)
    106: (48.4103, -4.4925), # Brest (Stade Francis-Le Blé)
    97: (50.6119, 3.1305),   # Lille (Stade Pierre-Mauroy)
    108: (50.4328, 2.8149),  # Lens (Stade Bollaert-Delelis)
    98: (49.2467, 4.0251),   # Reims (Stade Auguste-Delaune)
    110: (43.5833, 1.4342),  # Toulouse (Stadium de Toulouse)
    96: (47.2556, -1.5251),  # Nantes (Stade de la Beaujoire)
    116: (48.5844, 7.7486),  # Strasbourg (Stade de la Meinau)
    105: (47.7924, 3.5852),  # Auxerre (Stade de l'Abbé-Deschamps)
    77: (47.4725, -0.5512),  # Angers (Stade Raymond-Kopa)
    112: (45.4607, 4.3901),  # St Etienne (Stade Geoffroy-Guichard)
    111: (49.4938, 0.1077),  # Le Havre (Stade Océane)

    # --- 🇪🇸 LA LIGA (ID: 140) ---
    541: (40.4531, -3.6883), # Real Madrid (Santiago Bernabéu)
    529: (41.3809, 2.1228),  # FC Barcelona (Camp Nou)
    530: (40.4362, -3.5995), # Atletico Madrid (Metropolitano)
    546: (37.3840, -5.9705), # Real Betis (Benito Villamarín)
    536: (37.3841, -5.9902), # Sevilla (Sánchez-Pizjuán)
    532: (39.4746, -0.3582), # Valencia (Mestalla)
    531: (43.2635, -2.9483), # Athletic Bilbao (San Mamés)
    543: (43.3014, -1.9736), # Real Sociedad (Anoeta)
    533: (42.2318, -8.7126), # Celta Vigo (Balaídos)
    538: (40.4017, -3.7167), # Getafe (Coliseum Alfonso Pérez)
    540: (41.3478, 2.0755),  # Espanyol (RCDE Stadium)
    537: (42.8222, -1.6372), # Osasuna (El Sadar)
    728: (36.5026, -6.2731), # Cadiz (Nuevo Mirandilla)
    727: (39.5471, 2.6301),  # Mallorca (Visit Mallorca Estadi)
    534: (39.9441, -0.1032), # Villarreal (Estadio de la Cerámica)
    548: (41.6445, -4.7612), # Valladolid (José Zorrilla)
    547: (41.9614, 2.8286),  # Girona (Montilivi)
    730: (42.8371, -2.6882), # Alaves (Mendizorroza)
    554: (36.7341, -4.4265), # Malaga (La Rosaleda)
    551: (38.3572, -0.4912), # Hercules / Elche (Martínez Valero)

    # --- 🇮🇹 SERIE A (ID: 135) ---
    489: (45.4781, 9.1240),  # AC Milan (San Siro)
    497: (45.4781, 9.1240),  # Inter Milan (San Siro)
    496: (45.0901, 7.6413),  # Juventus (Allianz Stadium)
    492: (40.8279, 14.2495), # Napoli (Diego Armando Maradona)
    495: (41.9339, 12.4547), # AS Roma (Stadio Olimpico)
    487: (41.9339, 12.4547), # Lazio (Stadio Olimpico)
    502: (43.7766, 11.2822), # Fiorentina (Artemio Franchi)
    503: (45.6807, 9.6301),  # Atalanta (Gewiss Stadium)
    499: (45.4354, 10.9686), # Hellas Verona (Marc'Antonio Bentegodi)
    494: (45.0519, 7.6994),  # Torino (Stadio Olimpico Grande Torino)
    488: (44.4921, 11.3090), # Bologna (Renato Dall'Ara)
    505: (44.4423, 8.9281),  # Genoa (Luigi Ferraris)
    500: (44.6675, 10.6501), # Sassuolo (Mapei Stadium)
    504: (46.0815, 13.2007), # Udinese (Dacia Arena)
    498: (43.7198, 10.9421), # Empoli (Carlo Castellani)
    493: (40.3541, 18.2014), # Lecce (Via del Mare)
    491: (39.2001, 9.1264),  # Cagliari (Unipol Domus)
    514: (44.8015, 10.3385), # Parma (Ennio Tardini)
    515: (45.8114, 9.0717),  # Como (Stadio Giuseppe Sinigaglia)
    481: (45.4517, 12.3271), # Venezia (Pier Luigi Penzo)

    # --- 🇩🇪 BUNDESLIGA (ID: 78) ---
    157: (48.2188, 11.6247), # Bayern Munich (Allianz Arena)
    165: (51.4926, 7.4519),  # Dortmund (Signal Iduna Park)
    168: (51.0382, 7.0022),  # Leverkusen (BayArena)
    161: (52.4319, 10.8039), # Wolfsburg (Volkswagen Arena)
    169: (50.0686, 8.6455),  # Eintracht Frankfurt (Deutsche Bank Park)
    173: (51.3458, 12.3483), # RB Leipzig (Red Bull Arena)
    160: (48.7922, 9.2320),  # Stuttgart (MHPArena)
    163: (51.2179, 6.7328),  # M'gladbach (Borussia-Park)
    162: (53.0664, 8.8376),  # Werder Bremen (Weserstadion)
    167: (49.2394, 8.8875),  # Hoffenheim (PreZero Arena)
    170: (47.9889, 7.8932),  # Freiburg (Europa-Park Stadion)
    174: (49.9838, 8.2244),  # Mainz (Mewa Arena)
    172: (48.3328, 10.8861), # Augsburg (WWK Arena)
    176: (51.4889, 7.2361),  # Bochum (Vonovia Ruhrstadion)
    191: (52.4572, 13.5681), # Union Berlin (An der Alten Försterei)
    188: (48.6896, 10.1394), # Heidenheim (Voith-Arena)
    182: (53.5545, 9.9678),  # St. Pauli (Millerntor-Stadion)
    179: (54.3486, 10.1239), # Holstein Kiel (Holstein-Stadion)

    # --- 🇳🇱 EREDIVISIE (ID: 88) ---
    194: (52.3144, 4.9427),  # Ajax (Johan Cruyff Arena)
    197: (51.4417, 5.4674),  # PSV Eindhoven (Philips Stadion)
    209: (51.8939, 4.5231),  # Feyenoord (De Kuip)
    201: (52.6124, 4.7423),  # AZ Alkmaar (AFAS Stadion)
    198: (52.2366, 6.8375),  # FC Twente (De Grolsch Veste)
    202: (51.1928, 5.9812),  # Vitesse Arnhem (GelreDome)
    415: (52.5133, 6.0747),  # PEC Zwolle (MAC³PARK Stadion)
    424: (52.2037, 5.9208),  # Go Ahead Eagles (De Adelaarshorst)
    210: (52.9585, 5.9361),  # Heerenveen (Abe Lenstra Stadion)
    204: (51.6914, 5.2444),  # Willem II (Koning Willem II Stadion)
    670: (51.4172, 5.4411),  # NAC Breda (Rat Verlegh Stadion)

    # --- 🇵🇹 PRIMEIRA LIGA (ID: 94) ---
    211: (38.7527, -9.1847), # Benfica (Estádio da Luz)
    212: (41.1717, -8.5839), # FC Porto (Estádio do Dragão)
    228: (38.7612, -9.1617), # Sporting CP (Alvalade)
    214: (41.5614, -8.4312), # SC Braga (Estádio Municipal de Braga)
    217: (41.4531, -8.3175), # Vitoria Guimaraes (Dom Afonso Henriques)
    218: (41.3414, -8.4117), # Gil Vicente (Estádio Cidade de Barcelos)
    224: (41.1619, -8.6425), # Boavista (Estádio do Bessa)
    712: (39.2435, -8.6874), # Santa Clara (Estádio de São Miguel)
    221: (41.6939, -8.8471), # Vitoria Setubal / Moreirense

    # --- 🇹🇷 SÜPER LIG (ID: 203) ---
    610: (41.1034, 28.9910), # Galatasaray (Rams Park)
    611: (40.9877, 29.0370), # Fenerbahce (Şükrü Saracoğlu)
    607: (41.0394, 29.0020), # Besiktas (Tüpraş Stadyumu)
    549: (40.9515, 39.6300), # Trabzonspor (Papara Park)
    605: (39.9531, 32.8101), # Ankaragucu (Eryaman Stadyumu)
    596: (41.0116, 28.8184), # Kasimpasa (Recep Tayyip Erdoğan)
    618: (37.0583, 37.3800), # Gaziantep FK (Gaziantep Stadyumu)
    1001: (38.3375, 27.1350),# Goztepe (Gürsel Aksel Stadyumu)
    600: (41.2291, 36.4628), # Samsunspor (Samsun 19 Mayıs)

    # --- 🇧🇷 SÉRIE A (ID: 71) ---
    127: (-22.9121, -43.2302), # Flamengo (Maracanã)
    126: (-23.5489, -46.6361), # São Paulo (Morumbi)
    121: (-23.5275, -46.6783), # Palmeiras (Allianz Parque)
    131: (-22.8932, -43.2922), # Botafogo (Nilton Santos)
    118: (-23.5453, -46.4742), # Corinthians (Neo Química Arena)
    135: (-30.0655, -51.2359), # Internacional (Beira-Rio)
    130: (-30.0277, -51.1939), # Gremio (Arena do Grêmio)
    120: (-19.9231, -43.9458), # Atletico Mineiro (Arena MRV)
    124: (-22.9121, -43.2302), # Fluminense (Maracanã)
    128: (-25.4167, -49.2667), # Athletico-PR (Ligga Arena)
    134: (-12.9711, -38.5108), # Bahia (Arena Fonte Nova)
    122: (-15.8201, -47.8981), # Bragantino / Cruzeiro
    119: (-19.8658, -43.9711), # Cruzeiro (Mineirão)
    133: (-3.8067, -38.5217), # Fortaleza (Castelão)
    147: (-16.6971, -49.2562), # Atletico Goianiense

    # --- 🇸🇪 ALLSVENSKAN (ID: 113) ---
    342: (59.3728, 18.0000),  # AIK Solna (Strawberry Arena)
    343: (55.5849, 12.9884),  # Malmö FF (Eleda Stadion)
    344: (57.7351, 12.9348),  # IF Elfsborg (Borås Arena)
    345: (59.2911, 18.0839),  # Hammarby IF (Tele2 Arena)
    346: (59.2911, 18.0839),  # Djurgårdens IF (Tele2 Arena)
    347: (57.7061, 11.9803),  # IFK Göteborg (Gamla Ullevi)
    348: (59.6247, 16.5401),  # Västerås SK (Hitachi Energy Arena)
    349: (59.2274, 14.4447),  # Degerfors IF (Stora Valla)
    350: (58.5848, 16.1706),  # IFK Norrköping (PlatinumCars Arena)
    351: (57.7212, 11.9345),  # BK Häcken (Bravida Arena)
    352: (56.6784, 16.3475),  # Kalmar FF (Guldfågeln Arena)
    353: (59.8492, 17.6456),  # IK Sirius (Studenternas IP)
    354: (59.3622, 17.8681),  # Brommapojkarna (Grimsta IP)
    355: (57.7061, 11.9803),  # GAIS (Gamla Ullevi)
    356: (56.6853, 12.8664),  # Halmstads BK (Örjans Vall)
    357: (56.0223, 14.6974),  # Mjällby AIF (Strandvallen)

    # --- 🇪🇸 LALIGA 2 (ID: 141) ---
    535: (43.4628, -3.8047), # Racing Santander (El Sardinero)
    542: (43.5361, -5.6372), # Sporting Gijon (El Molinón)
    545: (43.3653, -5.8612), # Real Oviedo (Carlos Tartiere)
    544: (41.6366, -0.9018), # Zaragoza (La Romareda)
    539: (38.3572, -0.4912), # Elche (Martínez Valero)
    720: (39.4444, -0.3501), # Levante (Ciutat de València)

    # ==========================================
    # 🏴󠁧󠁢󠁥󠁮󠁧󠁿 PREMIER LEAGUE (Saison Complète)
    # ==========================================
    42: (51.5549, -0.1084),   # Arsenal (Emirates Stadium)
    66: (52.4827, -1.8847),   # Aston Villa (Villa Park)
    35: (50.7352, -1.8383),   # Bournemouth (Vitality Stadium)
    55: (51.4906, -0.2890),   # Brentford (Gtech Community)
    51: (50.8616, -0.0837),   # Brighton (Amex Stadium)
    49: (51.4817, -0.1910),   # Chelsea (Stamford Bridge)
    52: (51.3983, -0.0856),   # Crystal Palace (Selhurst Park)
    45: (53.4389, -2.9664),   # Everton (Goodison Park)
    43: (51.4750, -0.2217),   # Fulham (Craven Cottage)
    62: (52.0530, 1.1446),    # Ipswich Town (Portman Road)
    46: (52.6204, -1.1422),   # Leicester City (King Power)
    40: (53.4308, -2.9608),   # Liverpool (Anfield)
    50: (53.4831, -2.2004),   # Manchester City (Etihad)
    33: (53.4631, -2.2913),   # Manchester United (Old Trafford)
    34: (54.9756, -1.6217),   # Newcastle United (St. James' Park)
    65: (52.9400, -1.1328),   # Nottingham Forest (City Ground)
    41: (50.9058, -1.3911),   # Southampton (St Mary's)
    47: (51.6044, -0.0664),   # Tottenham Hotspur (Spurs Stadium)
    48: (51.5386, -0.0166),   # West Ham United (London Stadium)
    39: (52.5902, -2.1304),   # Wolverhampton (Molineux)

    # ==========================================
    # 🏴󠁧󠁢󠁥󠁮󠁧󠁿 CHAMPIONSHIP (Les principaux cadors)
    # ==========================================
    63: (53.7778, -1.5722),   # Leeds United (Elland Road)
    44: (53.7890, -2.2302),   # Burnley (Turf Moor)
    70: (53.3703, -1.4708),   # Sheffield United (Bramall Lane)
    1359: (51.8842, -0.4317), # Luton Town (Kenilworth Road)
    60: (52.5090, -1.9639),   # West Bromwich (The Hawthorns)
    71: (52.6221, 1.3086),    # Norwich City (Carrow Road)
    67: (53.7461, -0.3678),   # Hull City (MKM Stadium)
    746: (54.9144, -1.3883),  # Sunderland (Stadium of Light)
    68: (54.5783, -1.2169),   # Middlesbrough (Riverside Stadium)
    74: (52.4481, -1.4956),   # Coventry City (CBS Arena)
    58: (51.5093, -0.2322),   # QPR (Loftus Road)
    72: (51.6428, -3.9351),   # Swansea City (Swansea.com)
    64: (51.4816, -0.0507),   # Millwall (The Den)

    # ==========================================
    # 🇺🇸 MAJOR LEAGUE SOCCER (Franchises Majeures)
    # ==========================================
    9568: (26.1931, -80.1611), # Inter Miami (Chase Stadium)
    1602: (33.8644, -118.2611),# LA Galaxy (Dignity Health)
    1603: (34.0128, -118.2847),# LAFC (BMO Stadium)
    1615: (40.7367, -74.1503), # NY Red Bulls (Red Bull Arena)
    1614: (40.8296, -73.9262), # NYCFC (Yankee Stadium)
    1595: (47.5952, -122.3316),# Seattle Sounders (Lumen Field)
    1611: (45.5214, -122.6917),# Portland Timbers (Providence Park)
    1604: (33.7550, -84.4008), # Atlanta United (Mercedes-Benz)
    1608: (39.9680, -83.0173), # Columbus Crew (Lower.com)
    9569: (39.1114, -84.5228), # FC Cincinnati (TQL Stadium)
    1616: (28.5411, -81.3893), # Orlando City (Exploria Stadium)
    1598: (33.1544, -96.8353), # FC Dallas (Toyota Stadium)

    # ==========================================
    # 🇳🇴 ELITESERIEN (Les clubs du Grand Nord)
    # ==========================================
    268: (67.2778, 14.3917),  # Bodø/Glimt (Aspmyra - Cercle Polaire !)
    273: (62.7333, 7.1236),   # Molde (Aker Stadion)
    278: (63.4128, 10.4103),  # Rosenborg (Lerkendal Stadion)
    269: (60.3669, 5.3300),   # Brann Bergen (Brann Stadion)
    282: (58.9514, 5.7306),   # Viking (SR-Bank Arena)
    281: (69.6416, 18.9400),  # Tromso (Alfheim Stadion)
    274: (59.1969, 9.6108),   # Odd (Skagerak Arena)
    279: (59.1364, 10.1878),  # Sandefjord (Release Arena)

    # ==========================================
    # 🇧🇪 JUPILER PRO LEAGUE (Les clubs belges)
    # ==========================================
    569: (50.8344, 4.3006),   # Anderlecht (Lotto Park)
    561: (51.2117, 3.1931),   # Club Brugge (Jan Breydel)
    573: (51.0064, 3.7375),   # KAA Gent (Ghelamco Arena)
    564: (50.6094, 5.5444),   # Standard Liège (Sclessin)
    565: (51.0044, 5.5333),   # KRC Genk (Cegeka Arena)
    3393: (50.8178, 4.3267),  # Union SG (Stade Joseph Marien)
    558: (50.4161, 4.4533),   # Charleroi (Stade du Pays de Charleroi)

    # ==========================================
    # 🇮🇹 SERIE B (La bataille pour la montée)
    # ==========================================
    524: (38.1528, 13.3400),  # Palermo (Stadio Renzo Barbera)
    508: (44.4281, 8.9525),   # Sampdoria (Luigi Ferraris)
    512: (40.6711, 14.7872),  # Salernitana (Stadio Arechi)
    511: (41.6339, 13.3331),  # Frosinone (Stadio Benito Stirpe)
    520: (45.1328, 10.0356),  # Cremonese (Stadio Giovanni Zini)
    518: (43.7198, 10.4067),  # Pisa (Arena Garibaldi)
    517: (45.5683, 10.2311),  # Brescia (Stadio Mario Rigamonti)
    513: (44.1039, 9.8081),   # Spezia (Stadio Alberto Picco)
    509: (41.0847, 16.8400),  # Bari (Stadio San Nicola)

    # ==========================================
    # 🇨🇭 SUPER LEAGUE
    # ==========================================
    601: (46.9631, 7.4647),   # Young Boys (Wankdorf)
    659: (47.5416, 7.6201),   # Basel (St. Jakob-Park)
    663: (47.3827, 8.5039),   # Zürich (Letzigrund)
    661: (46.0239, 8.9600),   # Lugano (Cornaredo)
    662: (46.2089, 6.1286),   # Servette (Stade de Genève)
    665: (47.0331, 8.3050),   # Luzern (Swissporarena)
    660: (47.4081, 9.3083),   # St. Gallen (Kybunpark)
    664: (46.2336, 7.3750),   # Sion (Tourbillon)
}

# 💎 LE CATALOGUE OPTIMISÉ PAR GRID SEARCH 💎
CHAMPIONNATS = [
    # Les 3 ligues "Or" (Volume sain + Efficience battue)
    {"nom": "🇪🇸 La Liga", "id": 140, "key": "soccer_spain_la_liga", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 6, "rel": 18},
    {"nom": "🇩🇪 Bundesliga", "id": 78, "key": "soccer_germany_bundesliga", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 6, "rel": 16},
    {"nom": "🇳🇱 Eredivisie", "id": 88, "key": "soccer_netherlands_eredivisie", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 5, "rel": 16},
    {"nom": "🇮🇹 Serie A", "id": 135, "key": "soccer_italy_serie_a", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 6, "rel": 18},
    {"nom": "🇵🇹 Primeira Liga", "id": 94, "key": "soccer_portugal_primeira_liga", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 5, "rel": 16},
    {"nom": "🇹🇷 Süper Lig", "id": 203, "key": "soccer_turkey_super_league", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 17},
    {"nom": "🇸🇪 Allsvenskan", "id": 113, "key": "soccer_sweden_allsvenskan", "ev_min": 0.05, "ev_max": 0.15, "c1": 3, "euro": 3, "rel": 14},
    {"nom": "🇧🇷 Série A Brésil", "id": 71, "key": "soccer_brazil_campeonato", "ev_min": 0.05, "ev_max": 0.15, "c1": 6, "euro": 6, "rel": 17},
    {"nom": "🇫🇷 Ligue 1", "id": 61, "key": "soccer_france_ligue_one", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 6, "rel": 16},
    {"nom": "🇪🇸 LaLiga 2", "id": 141, "key": "soccer_spain_segunda_division", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 6, "rel": 19},
    {"nom": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League", "id": 39, "key": "soccer_epl", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 6, "rel": 18},
    {"nom": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Championship", "id": 40, "key": "soccer_efl_champ", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 6, "rel": 22},
    {"nom": "🇺🇸 MLS", "id": 253, "key": "soccer_usa_mls", "ev_min": 0.05, "ev_max": 0.15, "c1": 7, "euro": 9, "rel": 99},
    {"nom": "🇳🇴 Eliteserien", "id": 103, "key": "soccer_norway_eliteserien", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 14},
    {"nom": "🇧🇪 Jupiler Pro League", "id": 144, "key": "soccer_belgium_first_div", "ev_min": 0.05, "ev_max": 0.15, "c1": 6, "euro": 12, "rel": 13},
    {"nom": "🇮🇹 Serie B", "id": 136, "key": "soccer_italy_serie_b", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 8, "rel": 16},
    {"nom": "🇨🇭 Super League", "id": 207, "key": "soccer_switzerland_superleague", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 5, "rel": 11},
    {"nom": "🇦🇹 Bundesliga AT", "id": 218, "key": "soccer_austria_bundesliga", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 11},
    {"nom": "🇩🇰 Superliga", "id": 119, "key": "soccer_denmark_superliga", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 11},
    {"nom": "🏴󠁧󠁢󠁳󠁣󠁴󠁿 Premiership", "id": 179, "key": "soccer_spl", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 11},
    {"nom": "🇵🇱 Ekstraklasa", "id": 106, "key": "soccer_poland_ekstraklasa", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 16},
    {"nom": "🇫🇷 Ligue 2", "id": 62, "key": "soccer_france_ligue_two", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 3, "rel": 17},
    {"nom": "🇩🇪 Bundesliga 2", "id": 79, "key": "soccer_germany_bundesliga2", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 3, "rel": 16},
    {"nom": "🇸🇦 Pro League", "id": 307, "key": "soccer_saudi_arabia_pro_league", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 4, "rel": 16},
    # Sous-ligues (cotations Pinnacle moins affûtées)
    {"nom": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 League One", "id": 41, "key": "soccer_england_league1", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 6, "rel": 21},
    {"nom": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 League Two", "id": 42, "key": "soccer_england_league2", "ev_min": 0.05, "ev_max": 0.15, "c1": 3, "euro": 7, "rel": 23},
    {"nom": "🇩🇪 3. Liga", "id": 80, "key": "soccer_germany_liga3", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 3, "rel": 17},
    {"nom": "🇬🇷 Superleague Grèce", "id": 197, "key": "soccer_greece_super_league", "ev_min": 0.05, "ev_max": 0.15, "c1": 1, "euro": 4, "rel": 13},
    {"nom": "🇦🇺 A-League", "id": 188, "key": "soccer_australia_aleague", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 6, "rel": 99},
    {"nom": "🇧🇷 Série B Brésil", "id": 72, "key": "soccer_brazil_serie_b", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 4, "rel": 17},
    {"nom": "🇸🇪 Superettan", "id": 114, "key": "soccer_sweden_superettan", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 3, "rel": 14},
    {"nom": "🇫🇮 Veikkausliiga", "id": 244, "key": "soccer_finland_veikkausliiga", "ev_min": 0.05, "ev_max": 0.15, "c1": 1, "euro": 3, "rel": 11},
    {"nom": "🇮🇪 Premier Division Irlande", "id": 357, "key": "soccer_league_of_ireland", "ev_min": 0.05, "ev_max": 0.15, "c1": 1, "euro": 4, "rel": 9},
    {"nom": "🇯🇵 J1 League", "id": 98, "key": "soccer_japan_j_league", "ev_min": 0.05, "ev_max": 0.15, "c1": 3, "euro": 3, "rel": 18},
    {"nom": "🇰🇷 K League 1", "id": 292, "key": "soccer_korea_kleague1", "ev_min": 0.05, "ev_max": 0.15, "c1": 3, "euro": 4, "rel": 11},
    {"nom": "🇦🇷 Liga Profesional Argentine", "id": 128, "key": "soccer_argentina_primera_division", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 8, "rel": 99},
    {"nom": "🇨🇱 Primera División Chili", "id": 265, "key": "soccer_chile_campeonato", "ev_min": 0.05, "ev_max": 0.15, "c1": 2, "euro": 6, "rel": 15},
    {"nom": "🇲🇽 Liga MX", "id": 262, "key": "soccer_mexico_ligamx", "ev_min": 0.05, "ev_max": 0.15, "c1": 4, "euro": 10, "rel": 99},
]

# Saison API = année civile (printemps → automne)
LIGUES_ANNEE_CIVILE = {71, 113, 253, 103, 72, 114, 244, 357, 292, 128, 265}
# Saison API = année de fin (J1 depuis 2026 : saison 2027 = août 2026 → juin 2027)
LIGUES_SAISON_ANNEE_FIN = {98}
# Ligues sans trêve juin-juillet (pas de skip « off-season »)
LIGUES_SANS_PAUSE_ETE = LIGUES_ANNEE_CIVILE | LIGUES_SAISON_ANNEE_FIN | {207, 218, 119, 106, 188, 262}

URL_FOOTBALL = "https://v3.football.api-sports.io"
HEADERS_FB = {"x-apisports-key": API_FOOTBALL_KEY, "v": "3"}

# ==========================================
# 🛠️ 2. OUTILS SYSTÈME
# ==========================================
def _api_source_from_url(url: str) -> str | None:
    """Classe Odds / API-Football pour l'alerte ops (ignore météo etc.)."""
    u = (url or "").lower()
    if "api-sports" in u or "api-football" in u:
        return "football"
    if "the-odds-api" in u:
        return "odds"
    return None


def _noter_succes_api(source: str | None) -> None:
    if source:
        _echecs_api_consecutifs[source] = 0


async def alerter_api_down(
    session, source: str, detail: str, *, immediat: bool = False
) -> None:
    """
    Monitoring pur : échecs consécutifs Odds / API-Football → Telegram.
    Aucun effet sur EV / Kelly / filtres / prises.
    """
    if not FOOT_API_ALERT or not source:
        return

    n = _echecs_api_consecutifs.get(source, 0) + 1
    _echecs_api_consecutifs[source] = n
    if not immediat and n < max(1, FOOT_API_ALERT_SEUIL):
        return

    now = datetime.now(timezone.utc)
    dernier = _dernier_alerte_api.get(source)
    if dernier is not None:
        heures = (now - dernier).total_seconds() / 3600.0
        if heures < FOOT_API_ALERT_COOLDOWN_H:
            return

    label = _API_SOURCE_LABELS.get(source, source)
    msg = (
        f"🚨 *Alerte API down — {label}*\n"
        f"Échecs consécutifs : *{n}* "
        f"(seuil {FOOT_API_ALERT_SEUIL}"
        f"{', immédiat 401/403' if immediat else ''}).\n"
        f"Détail : `{detail[:120]}`\n"
        f"_Monitoring uniquement — aucune mise bloquée._"
    )
    await envoyer_telegram_async(session, msg)
    _dernier_alerte_api[source] = now
    log_info(f"🚨 Alerte API down ({label}) : {detail[:100]} (n={n})")


_API_FOOT_RPM = float(os.environ.get("FOOT_API_FOOTBALL_RPM", "300"))
_api_foot_next_ts = 0.0
_api_foot_lock: asyncio.Lock | None = None


async def _attendre_debit_api_football() -> None:
    """Espace les appels API-Football (limite par minute du plan) — évite les rafales 429."""
    global _api_foot_next_ts, _api_foot_lock
    if _API_FOOT_RPM <= 0:
        return
    if _api_foot_lock is None:
        _api_foot_lock = asyncio.Lock()
    async with _api_foot_lock:
        now = time.monotonic()
        wait = _api_foot_next_ts - now
        if wait > 0:
            await asyncio.sleep(wait)
        _api_foot_next_ts = max(now, _api_foot_next_ts) + 60.0 / _API_FOOT_RPM


async def fetch_async(session, url, headers=None, retries=3):
    source = _api_source_from_url(url)
    async with semaphore:
        for attempt in range(retries):
            if url.startswith(URL_FOOTBALL):
                await _attendre_debit_api_football()
            try:
                async with session.get(url, headers=headers, timeout=15) as response:
                    if response.status == 200:
                        remaining = response.headers.get('x-ratelimit-requests-remaining')
                        if remaining is not None and int(remaining) < 10:
                            log_info(f"⚠️ QUOTA API-Football bas : {remaining} requêtes restantes !")
                        _noter_succes_api(source)
                        return await response.json()
                    if response.status == 429:
                        wait = 60 * (attempt + 1)
                        log_info(f"🚫 Rate limit 429 (tentative {attempt+1}/{retries}) — pause {wait}s : {url[:80]}")
                        await asyncio.sleep(wait)
                        continue
                    log_info(f"⚠️ HTTP {response.status} (tentative {attempt+1}/{retries}) : {url[:80]}")
                    immediat = response.status in (401, 403)
                    await alerter_api_down(
                        session, source, f"HTTP {response.status}", immediat=immediat
                    )
                    return None
            except Exception as e:
                wait = 2 ** attempt
                log_info(f"⚠️ fetch_async erreur (tentative {attempt+1}/{retries}, pause {wait}s) : {e}")
                await asyncio.sleep(wait)
                if attempt == retries - 1:
                    await alerter_api_down(session, source, str(e), immediat=False)
                    return None
        await alerter_api_down(session, source, "retries épuisés (429)", immediat=False)
        return None


_CACHE_FETCH: dict[str, tuple[float, object]] = {}


async def fetch_cached(session, url, headers=None, ttl_s: float = 1800.0):
    """fetch_async avec cache mémoire (réponses non vides uniquement)."""
    now = time.time()
    hit = _CACHE_FETCH.get(url)
    if hit and now - hit[0] < ttl_s:
        return hit[1]
    data = await fetch_async(session, url, headers)
    if data:
        _CACHE_FETCH[url] = (now, data)
    return data


def _purger_cache_fetch(max_age_s: float = 86400.0) -> int:
    now = time.time()
    vieux = [k for k, (ts, _) in _CACHE_FETCH.items() if now - ts > max_age_s]
    for k in vieux:
        del _CACHE_FETCH[k]
    return len(vieux)

async def envoyer_telegram_async(session, msg):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as response:
            if response.status == 200: log_info("📱 Signal Telegram envoyé.")
    except Exception as e: log_info(f"⚠️ Erreur Telegram : {e}")


async def alerter_clv_moyenne_degradee(session) -> None:
    """
    Monitoring pur : si la CLV moyenne des N derniers paris (cote clôture connue)
    passe sous le seuil, alerte Telegram. Aucun effet sur EV / Kelly / filtres.
    """
    global _dernier_alerte_clv_moyenne
    if not FOOT_CLV_ALERT_MOYENNE:
        return
    fenetre = max(5, FOOT_CLV_ALERT_FENETRE)
    try:
        async with db_lock:
            async with db_conn.execute(
                """
                SELECT clv FROM paris_log
                WHERE cote_cloture > 1.0
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (fenetre,),
            ) as cur:
                rows = await cur.fetchall()
    except Exception as e:
        log_info(f"⚠️ Alerte CLV moyenne : lecture DB échouée : {e}")
        return

    if len(rows) < fenetre:
        return

    vals = [float(r[0]) for r in rows if r[0] is not None]
    if len(vals) < fenetre:
        return

    mean_clv = sum(vals) / len(vals)
    if mean_clv >= FOOT_CLV_ALERT_SEUIL:
        return

    now = datetime.now(timezone.utc)
    if _dernier_alerte_clv_moyenne is not None:
        heures = (now - _dernier_alerte_clv_moyenne).total_seconds() / 3600.0
        if heures < FOOT_CLV_ALERT_COOLDOWN_H:
            return

    n_neg = sum(1 for v in vals if v < 0)
    msg = (
        f"⚠️ *Alerte CLV moyenne*\n"
        f"CLV moy. *{mean_clv:+.2%}* sur les *{fenetre}* derniers paris "
        f"(seuil {FOOT_CLV_ALERT_SEUIL:+.0%}).\n"
        f"Négatifs : {n_neg}/{fenetre}\n"
        f"_Monitoring uniquement — aucune mise bloquée._"
    )
    await envoyer_telegram_async(session, msg)
    _dernier_alerte_clv_moyenne = now
    log_info(
        f"⚠️ Alerte CLV moyenne envoyée : {mean_clv:+.2%} "
        f"(n={fenetre}, seuil={FOOT_CLV_ALERT_SEUIL:+.0%})"
    )

SKIPS_NOM_FOOT = "journal_skips_foot.csv"
FICHIER_SKIPS_FOOT = chemin_skips(SKIPS_NOM_FOOT)
HISTORIQUE_CSV_LOCAL = "historique_sniper.csv"
PA_DATA_DIR = "/home/chienblanc/data"
HISTORIQUE_CSV_PA = f"{PA_DATA_DIR}/{HISTORIQUE_CSV_LOCAL}"
PA_CSV_LEGACY = os.path.join(os.path.expanduser("~"), HISTORIQUE_CSV_LOCAL)

_PARIS_LOG_EXPORT_SQL = """
    SELECT
        id_match          AS ID_Match,
        equipe            AS Equipe,
        handicap          AS Handicap,
        cote_prise        AS Cote_Prise,
        mise              AS Mise,
        cote_cloture      AS Cote_Cloture,
        edge_detecte      AS Edge,
        p_modele          AS Prob_Modele,
        clv               AS CLV,
        statut            AS Statut,
        resultat          AS Profit_Unites,
        ligue             AS Ligue,
        is_lineup_official AS Compo_Officielle,
        equipe_dom        AS Equipe_Dom,
        equipe_ext        AS Equipe_Ext,
        kickoff           AS Kickoff,
        timestamp         AS Date,
        marche            AS Marche,
        heures_avant_ko   AS Heures_Avant_KO,
        cote_ouverture    AS Cote_Ouverture,
        ligne_ouverture   AS Ligne_Ouverture,
        ligne_cloture     AS Ligne_Cloture,
        ligne_changee     AS Ligne_Changee,
        p_novig_prise     AS P_Novig_Prise,
        p_novig_cloture   AS P_Novig_Cloture,
        clv_novig         AS CLV_Novig,
        p_brut            AS Prob_Brute,
        ev_modele         AS EV_Modele,
        lambda_dom        AS Lambda_Dom,
        lambda_ext        AS Lambda_Ext,
        tier              AS Tier,
        version_modele    AS Version_Modele,
        event_id          AS Event_ID
    FROM paris_log
    ORDER BY timestamp DESC
"""


def _chemin_historique_csv() -> str:
    """PythonAnywhere → /home/chienblanc/data/, sinon répertoire courant."""
    return HISTORIQUE_CSV_PA if os.path.isdir(PA_DATA_DIR) else HISTORIQUE_CSV_LOCAL


def publier_historique_dashboard(csv_path: str | None = None):
    """Upload FTP optionnel si le bot tourne en local (dashboard lit chienblanc.pythonanywhere.com/data/)."""
    csv_path = csv_path or _chemin_historique_csv()
    if os.path.isdir(PA_DATA_DIR) and csv_path.startswith(PA_DATA_DIR):
        return
    if not os.path.isfile(csv_path):
        return
    ftp_user = os.environ.get("PA_FTP_USER", "")
    ftp_pass = os.environ.get("PA_FTP_PASSWORD", "")
    if not ftp_user or not ftp_pass:
        return
    ftp_host = os.environ.get("PA_FTP_HOST", "ftp.pythonanywhere.com")
    remote_dir = os.environ.get("PA_FTP_REMOTE_DIR", PA_DATA_DIR)
    remote_name = os.path.basename(csv_path)
    try:
        with ftplib.FTP(ftp_host, timeout=30) as ftp:
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(remote_dir)
            with open(csv_path, "rb") as f:
                ftp.storbinary(f"STOR {remote_name}", f)
        log_info(f"📤 {remote_name} uploadé → {ftp_host}{remote_dir}/{remote_name}")
    except Exception as e:
        log_info(f"⚠️ Upload FTP historique foot échoué : {e}")


def _miroir_csv_legacy(csv_path: str) -> None:
    """Copie vers ~/historique_sniper.csv si le static PA sert ~/ et non ~/data/."""
    legacy = os.environ.get("FOOT_CSV_LEGACY", PA_CSV_LEGACY)
    if not os.path.isdir(PA_DATA_DIR) or not csv_path.startswith(PA_DATA_DIR):
        return
    if os.path.abspath(csv_path) == os.path.abspath(legacy):
        return
    try:
        shutil.copy2(csv_path, legacy)
        log_info(f"📄 CSV copié (static legacy) → {legacy}")
    except OSError as e:
        log_info(f"⚠️ Copie CSV legacy échouée : {e}")


SNAPSHOTS_CSV_NOM = "snapshots_foot.csv"
FOOT_SNAPSHOTS_EXPORT_JOURS = float(os.environ.get("FOOT_SNAPSHOTS_EXPORT_JOURS", "90"))
FOOT_SNAPSHOTS_EXPORT_MIN = float(os.environ.get("FOOT_SNAPSHOTS_EXPORT_MIN", "60"))
_dernier_export_snapshots = 0.0


async def exporter_snapshots_csv(force: bool = False) -> int:
    """Exporte les snapshots Pinnacle récents (explorateur de mouvements du dashboard).
    Throttlé à FOOT_SNAPSHOTS_EXPORT_MIN ; 0 jour = désactivé."""
    global _dernier_export_snapshots
    if not FOOT_SNAPSHOTS_ACTIF or FOOT_SNAPSHOTS_EXPORT_JOURS <= 0:
        return 0
    now = time.monotonic()
    if not force and _dernier_export_snapshots and now - _dernier_export_snapshots < FOOT_SNAPSHOTS_EXPORT_MIN * 60:
        return 0
    _dernier_export_snapshots = now
    depuis = _iso_utc(datetime.now(timezone.utc) - timedelta(days=FOOT_SNAPSHOTS_EXPORT_JOURS))
    async with db_lock:
        async with db_conn.execute(
            """SELECT s.event_id AS Event_ID, e.ligue AS Ligue, e.ligue_id AS Ligue_ID,
                      e.home AS Equipe_Dom, e.away AS Equipe_Ext, e.kickoff AS Kickoff,
                      s.market AS Marche, s.selection AS Selection, s.line AS Ligne,
                      s.price AS Cote, s.ts AS Ts, s.heures_avant_ko AS Heures_Avant_KO,
                      s.is_opening AS Ouverture, s.bet_limit AS Limite_Pinnacle
               FROM odds_snapshots s JOIN odds_events e ON e.event_id = s.event_id
               WHERE e.kickoff >= ?
               ORDER BY s.event_id, s.market, s.selection, s.line, s.ts""",
            (depuis,),
        ) as cur:
            rows = await cur.fetchall()
            colonnes = [d[0] for d in cur.description]
    csv_path = os.path.join(os.path.dirname(_chemin_historique_csv()) or ".", SNAPSHOTS_CSV_NOM)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(colonnes)
        w.writerows(rows)
    os.replace(tmp, csv_path)
    publier_historique_dashboard(csv_path)
    logging.info(f"[SNAP] export {len(rows)} snapshot(s) → {csv_path}")
    return len(rows)


async def exporter_historique_csv():
    """
    Exporte paris_log vers le CSV lu par le dashboard Streamlit.
    Colonnes alignées sur dashboard_foot.py (+ Equipe_Dom/Ext pour les totaux).
    """
    async with db_lock:
        async with db_conn.execute(_PARIS_LOG_EXPORT_SQL) as cursor:
            rows = await cursor.fetchall()
            colonnes = [desc[0] for desc in cursor.description]

    csv_path = _chemin_historique_csv()
    os.makedirs(os.path.dirname(csv_path), exist_ok=True) if os.path.dirname(csv_path) else None

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(colonnes)
        writer.writerows(rows)

    log_info(f"📄 CSV exporté ({len(rows)} paris) → {csv_path}")
    _miroir_csv_legacy(csv_path)
    publier_historique_dashboard(csv_path)

async def actualiser_kelly_adaptatif():
    """
    Ajuste KELLY_COURANT selon le drawdown actuel de la bankroll,
    puis applique un multiplicateur Brier (BSS récent) si activé.

    Paliers drawdown (basés sur KELLY_FRAC = 0.05) :
      • Drawdown < 8%   → Kelly normal (0.05)   — performance nominale
      • Drawdown 8-15%  → Kelly réduit (0.035)  — phase de récupération
      • Drawdown > 15%  → Kelly réduit (0.025)  — protection capital critique
    """
    global KELLY_COURANT
    try:
        async with db_lock:
            async with db_conn.execute(
                "SELECT resultat FROM paris_log WHERE statut != 'PENDING' ORDER BY timestamp ASC"
            ) as cursor:
                rows = await cursor.fetchall()

        if not rows:
            KELLY_COURANT = KELLY_FRAC
            return

        bankroll = 100.0
        peak = bankroll
        for (pnl,) in rows:
            bankroll += (pnl or 0)
            if bankroll > peak:
                peak = bankroll

        drawdown = (peak - bankroll) / peak if peak > 0 else 0.0

        if drawdown > 0.15:
            kelly_base = 0.025
            log_info(f"⚠️ Kelly réduit à 0.025 — Drawdown critique : {drawdown:.1%}")
        elif drawdown > 0.08:
            kelly_base = 0.035
            log_info(f"⚠️ Kelly réduit à 0.035 — Drawdown modéré : {drawdown:.1%}")
        else:
            kelly_base = KELLY_FRAC

        mult_brier = await _multiplicateur_kelly_brier_foot()
        KELLY_COURANT = round(kelly_base * mult_brier, 4)
    except Exception as e:
        log_info(f"⚠️ actualiser_kelly_adaptatif : {e}")
        KELLY_COURANT = KELLY_FRAC


async def _lire_brier_recent_foot(fenetre: int | None = None):
    """
    Brier score sur les N derniers paris clôturés + baseline p*(1-p).
    Utilise p_modele (probabilité fair implicite 1/cote_fair, pas l'EV).
    Exclut les anciennes lignes où p_modele stockait par erreur ev_modele (~0.05-0.15).
    """
    fenetre = fenetre or FOOT_KELLY_BRIER_FENETRE
    async with db_lock:
        async with db_conn.execute(
            """SELECT p_modele, statut FROM paris_log
               WHERE statut IN ('WON','HALF-WON','LOST','HALF-LOST')
               ORDER BY timestamp ASC"""
        ) as cursor:
            rows = await cursor.fetchall()

    if not rows:
        return None, None, 0

    # p_modele valide : probabilité implicite (0.15–0.95), pas un EV historique
    valid = [
        (p, 1.0 if s in ('WON', 'HALF-WON') else 0.0)
        for p, s in rows
        if p and 0.15 < p < 0.95
    ]
    if len(valid) < FOOT_KELLY_BRIER_MIN_PARIS:
        return None, None, len(valid)

    recent = valid[-fenetre:]
    if len(recent) < FOOT_KELLY_BRIER_MIN_PARIS:
        return None, None, len(recent)

    ps = np.array([p for p, _ in recent])
    outcomes = np.array([o for _, o in recent])
    brier = float(((ps - outcomes) ** 2).mean())
    brier_baseline = float((ps * (1 - ps)).mean())
    return brier, brier_baseline, len(recent)


async def _multiplicateur_kelly_brier_foot() -> float:
    """Réduit Kelly si BSS récent négatif (modèle mal calibré vs confiance affichée)."""
    if not FOOT_KELLY_BRIER_ACTIF:
        return 1.0
    brier, brier_baseline, n = await _lire_brier_recent_foot()
    if brier is None or not brier_baseline or FOOT_KELLY_BSS_SENSIBILITE <= 0:
        return 1.0
    bss = 1.0 - (brier / brier_baseline)
    if bss >= 0:
        return 1.0
    mult = round(min(max(1.0 + bss / FOOT_KELLY_BSS_SENSIBILITE, FOOT_KELLY_BSS_MULT_MIN), 1.0), 3)
    if mult < 1.0:
        log_info(
            f"⚠️ Kelly Brier : BSS récent {bss:+.2f} sur {n} paris "
            f"(Brier {brier:.3f} vs baseline {brier_baseline:.3f}) → mises x{mult:.2f}"
        )
    return mult


def _ligue_id_par_nom(nom_ligue: str):
    for lg in CHAMPIONNATS:
        if lg["nom"] == nom_ligue:
            return lg["id"]
    for lg in CHAMPIONNATS:
        if lg["nom"] in nom_ligue:
            return lg["id"]
    return None


def obtenir_saison_api(nom_ligue):
    now = datetime.now()
    lid = _ligue_id_par_nom(nom_ligue)
    if lid in LIGUES_ANNEE_CIVILE:
        return now.year
    if lid in LIGUES_SAISON_ANNEE_FIN:
        return now.year + 1 if now.month >= 7 else now.year
    # Calendrier hivernal (août → mai) ; en juin-juillet la saison précédente reste la référence
    return now.year - 1 if now.month < 7 else now.year


def _debut_saison_iso(nom_ligue: str, saison: int) -> str:
    """Borne basse kickoff/timestamp pour compter les AH d'une saison API."""
    lid = _ligue_id_par_nom(nom_ligue)
    if lid in LIGUES_ANNEE_CIVILE:
        return f"{saison}-01-01"
    if lid in LIGUES_SAISON_ANNEE_FIN:
        return f"{saison - 1}-07-01"
    return f"{saison}-07-01"


async def compter_ah_ligue_saison(conn, ligue_nom: str, saison: int) -> int:
    """Nombre de paris AH déjà loggés pour cette ligue depuis le début de saison."""
    debut = _debut_saison_iso(ligue_nom, saison)
    like_ligue = f"%{ligue_nom}%[spreads]%"
    async with conn.execute(
        """SELECT COUNT(*) FROM paris_log
           WHERE ligue LIKE ?
             AND (
               (kickoff IS NOT NULL AND kickoff >= ?)
               OR (kickoff IS NULL AND timestamp >= ?)
             )""",
        (like_ligue, debut, debut),
    ) as cur:
        row = await cur.fetchone()
    return int(row[0] or 0) if row else 0


def _bornes_ev_marche(market_key: str, ligue: dict, bump_rotation: float) -> tuple[float, float]:
    """
    EV min/max par marché.
    P1 AH : EV max FOOT_EV_MAX_AH + EV min tier.
    P1 totals : EV max FOOT_EV_MAX_TOTALS + EV min tier (même grille Top/Mid/Niche).
    """
    if market_key == 'spreads' and FOOT_P1_AH:
        if FOOT_EV_MIN_AH_TIER:
            ev_lo = get_ev_min_spreads_ligue(ligue['id'], ligue['ev_min'])
        else:
            ev_lo = ligue['ev_min']
        return ev_lo + bump_rotation, FOOT_EV_MAX_AH
    if market_key == 'totals' and FOOT_P1_TOTALS:
        if FOOT_EV_MIN_TOTALS_TIER:
            ev_lo = get_ev_min_spreads_ligue(ligue['id'], ligue['ev_min'])
        else:
            ev_lo = ligue['ev_min']
        return ev_lo + bump_rotation, FOOT_EV_MAX_TOTALS
    return ligue['ev_min'] + bump_rotation, ligue['ev_max']


def _marche_autorise(market_key: str, ligue_id: int) -> bool:
    """Kill-switch marchés + gels ligue×marché (bilan live)."""
    if market_key not in FOOT_MARCHES_ACTIFS:
        return False
    if market_key == "spreads" and ligue_id in FOOT_AH_LIGUES_EXCLUES:
        return False
    if market_key == "totals" and ligue_id in FOOT_TOTALS_LIGUES_EXCLUES:
        return False
    return True


async def obtenir_meteo(session, team_home_id, kickoff_dt=None):
    """
    Récupère la météo prévue à l'heure du coup d'envoi (forecast).
    Si kickoff_dt est None ou H < 4, fallback sur la météo actuelle.
    Utilise forecast 3h si disponible (OpenWeather gratuit).
    """
    coords = STADES_GPS.get(team_home_id)
    if not coords:
        return 0.0, 0.0

    lat, lon = coords
    now_utc = datetime.now(timezone.utc)

    try:
        # Forecast disponible si le match est dans les 5 jours et H > 1h
        if kickoff_dt and (kickoff_dt - now_utc).total_seconds() > 3600:
            url_fc = (f"https://api.openweathermap.org/data/2.5/forecast"
                      f"?lat={lat}&lon={lon}&appid={API_METEO_KEY}&units=metric&cnt=16")
            res_fc = await fetch_async(session, url_fc)
            if res_fc and res_fc.get('list'):
                # Trouver l'entrée forecast la plus proche de l'heure du KO
                ko_ts = kickoff_dt.timestamp()
                best = min(res_fc['list'], key=lambda e: abs(e['dt'] - ko_ts))
                vent_kmh = best.get('wind', {}).get('speed', 0) * 3.6
                pluie_mm = best.get('rain', {}).get('3h', 0)
                return vent_kmh, pluie_mm

        # Fallback : météo actuelle (si match < 1h ou forecast indisponible)
        url_cur = (f"https://api.openweathermap.org/data/2.5/weather"
                   f"?lat={lat}&lon={lon}&appid={API_METEO_KEY}&units=metric")
        res = await fetch_async(session, url_cur)
        if res:
            vent_kmh = res.get('wind', {}).get('speed', 0) * 3.6
            pluie_mm = res.get('rain', {}).get('1h', 0)
            return vent_kmh, pluie_mm
    except Exception as e:
        log_info(f"⚠️ Erreur Météo : {e}")

    return 0.0, 0.0

def appliquer_penalite_meteo(xg_base, vent_kmh, pluie_mm):
    """Baisse les xG si les conditions sont dantesques."""
    multiplicateur = 1.0

    if vent_kmh > 35:
        multiplicateur -= 0.10
    elif vent_kmh > 25:
        multiplicateur -= 0.05

    if pluie_mm > 5:
        multiplicateur -= 0.05

    multiplicateur = max(0.80, multiplicateur)
    return xg_base * multiplicateur

# ==========================================
# 🗄️ COLLECTE HISTORIQUE — scores_matchs
# ==========================================
async def collecter_scores_historiques(session, ligue, saison):
    """
    Récupère tous les matchs FT d'une ligue/saison et les insère dans scores_matchs.
    Appelé une fois par jour pour alimenter l'estimation MLE de ρ.
    Fonctionne par lots de 20 fixtures pour respecter les limites API-Football.
    """
    url = f"{URL_FOOTBALL}/fixtures?league={ligue['id']}&season={saison}&status=FT"
    data = await fetch_async(session, url, HEADERS_FB)
    if not data or not data.get('response'):
        return 0

    fixtures = data['response']
    inserts = 0
    for i in range(0, len(fixtures), 20):
        lot = fixtures[i:i+20]
        async with db_lock:
            await db_conn.executemany(
                "INSERT OR IGNORE INTO scores_matchs "
                "(id_match, ligue_id, saison, buts_dom, buts_ext, team_dom_id, team_ext_id, match_date) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [
                    (f['fixture']['id'],
                     f['league']['id'],
                     f['league']['season'],
                     f['goals']['home'],
                     f['goals']['away'],
                     f['teams']['home']['id'],
                     f['teams']['away']['id'],
                     f['fixture']['date'])
                    for f in lot
                    if f['goals']['home'] is not None and f['goals']['away'] is not None
                ]
            )
            await db_conn.commit()
        inserts += sum(
            1 for f in lot
            if f['goals']['home'] is not None and f['goals']['away'] is not None
        )

    log_info(f"📊 scores_matchs : {inserts} matchs FT chargés pour {ligue['nom']} {saison}.")
    return inserts


# ==========================================
# 🧮 3. RÈGLEMENTS & STATS
# ==========================================
async def _regler_skips_foot(session):
    """P&L fictif 1u des écartés, scores API-Football (même barème AH que le journal)."""
    if not skips_actif("FOOT"):
        return
    import csv as _csv
    if not os.path.isfile(FICHIER_SKIPS_FOOT):
        return
    with open(FICHIER_SKIPS_FOOT, encoding="utf-8", newline="") as f:
        rows = [r for r in _csv.DictReader(f) if r.get("Statut") == "ECARTE"]
    ids = []
    now = datetime.now(timezone.utc)
    for r in rows:
        ko = r.get("Kickoff") or ""
        try:
            dt = datetime.fromisoformat(ko.replace("Z", "+00:00"))
            if now < dt + timedelta(hours=2):
                continue
        except Exception:
            continue
        try:
            ids.append(int(r.get("ID_Match")))
        except (TypeError, ValueError):
            continue
    ids = list(dict.fromkeys(ids))
    scores = {}
    for i in range(0, len(ids), 20):
        lot = ids[i:i + 20]
        data = await fetch_async(session, f"{URL_FOOTBALL}/fixtures?ids={'-'.join(map(str, lot))}", HEADERS_FB)
        if not data or not data.get("response"):
            continue
        for fx in data["response"]:
            st = fx["fixture"]["status"]["short"]
            fid = fx["fixture"]["id"]
            if st in ("CANC", "ABD", "AWD", "WO"):
                scores[fid] = ("VOID", None, None, None, None)
            elif st in ("FT", "AET", "PEN"):
                gh, ga = fx["goals"]["home"], fx["goals"]["away"]
                if gh is None or ga is None:
                    continue
                scores[fid] = (
                    "OK", ga, gh,
                    fx["teams"]["home"]["name"], fx["teams"]["away"]["name"],
                )

    def _settle(row):
        try:
            fid = int(row.get("ID_Match"))
        except (TypeError, ValueError):
            return None
        info = scores.get(fid)
        if not info:
            return None
        if info[0] == "VOID":
            return {"statut": "VOID_FICTIF", "resultat": "VOID", "pl": "0.00"}
        _ok, ga, gh, nom_home, nom_away = info
        marche = row.get("Marche") or ""
        sel = row.get("Selection") or ""
        try:
            h_val = float(row.get("Handicap"))
            cote = float(row.get("Cote_Ref"))
        except (TypeError, ValueError):
            return None
        if marche == "totals":
            total = gh + ga
            diff = (total - h_val) if str(sel).lower() == "over" else (h_val - total)
        else:
            is_h = sel == (row.get("Domicile") or "") or sel == nom_home
            diff = (gh + h_val - ga) if is_h else (ga + h_val - gh)
        if diff > 0.25 + _EPS_AH:
            mult, stat, res = cote - 1, "GAGNE_FICTIF", "WON"
        elif abs(diff - 0.25) < _EPS_AH:
            mult, stat, res = (cote - 1) / 2, "HALF_GAGNE_FICTIF", "HALF-WON"
        elif abs(diff) < _EPS_AH:
            mult, stat, res = 0, "PUSH_FICTIF", "VOID"
        elif abs(diff + 0.25) < _EPS_AH:
            mult, stat, res = -0.5, "HALF_PERDU_FICTIF", "HALF-LOST"
        else:
            mult, stat, res = -1.0, "PERDU_FICTIF", "LOST"
        return {
            "statut": stat, "resultat": res, "pl": f"{round(mult, 2):.2f}",
            "score_ext": ga, "score_dom": gh,
        }

    regler_skips(FICHIER_SKIPS_FOOT, _settle)


def pari_invalide_si_report(status, kickoff_log, kickoff_api, seuil_h=None) -> bool:
    """True si un pari PENDING ne doit plus être tenu : match reporté ou coup d'envoi décalé.

    PST annule toujours. Un décalage inférieur ou égal à seuil_h (défaut FOOT_REPORT_ECART_H)
    laisse le pari en place. Sans les deux coups d'envoi, seul PST annule.
    """
    if str(status or "").strip().upper() == "PST":
        return True
    if seuil_h is None:
        seuil_h = FOOT_REPORT_ECART_H
    ancien = _parse_kickoff_dt(kickoff_log)
    nouveau = _parse_kickoff_dt(kickoff_api)
    if ancien is None or nouveau is None:
        return False
    return abs((nouveau - ancien).total_seconds()) > float(seuil_h) * 3600.0


async def _annuler_pari_reporte(session, id_m, equipe_pari, h_val, ligue_tag, kickoff_log, kickoff_api, status_short):
    """Retire un pari PENDING dont le match n'aura pas lieu à la date prévue, pour pouvoir le réanalyser."""
    async with db_lock:
        cur = await db_conn.execute(
            "DELETE FROM paris_log WHERE id_match=? AND equipe=? AND handicap=? AND statut='PENDING'",
            (id_m, equipe_pari, h_val),
        )
        await db_conn.commit()
        supprime = cur.rowcount
    if not supprime:
        return
    log_info(
        f"↩️ Report {status_short} : {equipe_pari} ({h_val}) {ligue_tag} "
        f"annulé — KO {kickoff_log} → {kickoff_api}. Le match sera réanalysé."
    )
    await envoyer_telegram_async(
        session,
        "↩️ *Pari annulé — match reporté*\n"
        f"🏷 {ligue_tag}\n"
        f"💎 {equipe_pari} ({h_val})\n"
        f"📅 {kickoff_log} → {kickoff_api}\n"
        "_Le pari est retiré. Le match sera réanalysé à la nouvelle date._",
    )


async def verifier_resultats_matchs(session):
    async with db_lock:
        async with db_conn.execute(
            "SELECT id_match, equipe, handicap, cote_prise, mise, ligue, equipe_dom, equipe_ext, kickoff "
            "FROM paris_log WHERE statut='PENDING'"
        ) as cursor:
            paris = await cursor.fetchall()

    if not paris: return

    # Tous les PENDING sont revus à chaque cycle : un report peut être annoncé
    # alors que le nouveau coup d'envoi est encore dans le futur.
    ids_a_verifier = list(dict.fromkeys(p[0] for p in paris))

    for i in range(0, len(ids_a_verifier), 20):
        lot_ids = ids_a_verifier[i:i+20]
        ids_str = "-".join(map(str, lot_ids))
        data = await fetch_async(session, f"{URL_FOOTBALL}/fixtures?ids={ids_str}", HEADERS_FB)

        if not data or not data.get('response'): continue

        resultats_dict = {f['fixture']['id']: f for f in data['response']}

        for p in paris:
            id_m, equipe_pari, h_val, cote, mise_initiale, ligue_tag, eq_dom_log, eq_ext_log, kickoff_log = p
            f = resultats_dict.get(id_m)
            if not f: continue

            status_short = f['fixture']['status']['short']
            kickoff_api = f['fixture'].get('date')

            if pari_invalide_si_report(status_short, kickoff_log, kickoff_api):
                await _annuler_pari_reporte(
                    session, id_m, equipe_pari, h_val, ligue_tag, kickoff_log, kickoff_api, status_short,
                )
                try:
                    dt_obj = _parse_kickoff_dt(kickoff_api)
                    if dt_obj is not None:
                        cache_heures_matchs[id_m] = dt_obj
                except Exception:
                    pass
                continue

            # Statuts "en cours / pas encore joué" : rien à régler, on garde le pari PENDING.
            # TBD reste ici : tant que la date ne bouge pas au-delà du seuil, le pari est conservé.
            if status_short in ['NS', 'TBD', '1H', 'HT', '2H', 'ET', 'BT', 'P', 'SUSP', 'INT']:
                try:
                    dt_obj = _parse_kickoff_dt(kickoff_api)
                    if dt_obj is not None:
                        cache_heures_matchs[id_m] = dt_obj
                        if kickoff_api and str(kickoff_api) != str(kickoff_log or ""):
                            async with db_lock:
                                await db_conn.execute(
                                    "UPDATE paris_log SET kickoff=? "
                                    "WHERE id_match=? AND equipe=? AND handicap=? AND statut='PENDING'",
                                    (kickoff_api, id_m, equipe_pari, h_val),
                                )
                                await db_conn.commit()
                except Exception:
                    pass
                continue

            # Statuts terminaux sans score exploitable : annulé, abandonné, ou résultat technique
            # (walkover / défaite administrative). On rembourse (VOID) plutôt que de laisser le pari
            # PENDING indéfiniment — on ne peut pas déterminer un règlement fiable sur handicap/total.
            if status_short in ['CANC', 'ABD', 'AWD', 'WO']:
                async with db_lock:
                    await db_conn.execute(
                        "UPDATE paris_log SET statut='VOID', resultat=0.0 "
                        "WHERE id_match=? AND equipe=? AND handicap=?",
                        (id_m, equipe_pari, h_val)
                    )
                    await db_conn.commit()
                log_info(f"🚫 Match {status_short} : {equipe_pari} ({h_val}) -> VOID (remboursé, non réglable)")
                continue

            if status_short in ['FT', 'AET', 'PEN']:
                gh, ga = f['goals']['home'], f['goals']['away']
                if gh is None or ga is None: continue

                # Enregistrer le score pour l'estimation dynamique de ρ
                ligue_id_match = f['league']['id']
                saison_match   = f['league']['season']
                dom_id_match   = f['teams']['home']['id']
                ext_id_match   = f['teams']['away']['id']
                async with db_lock:
                    await db_conn.execute(
                        "INSERT OR IGNORE INTO scores_matchs "
                        "(id_match, ligue_id, saison, buts_dom, buts_ext, team_dom_id, team_ext_id, match_date) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (id_m, ligue_id_match, saison_match, gh, ga, dom_id_match, ext_id_match,
                         f['fixture']['date'])
                    )
                    await db_conn.commit()

                if "[totals]" in ligue_tag:
                    total_buts = gh + ga
                    diff = (total_buts - h_val) if "Over" in equipe_pari else (h_val - total_buts)
                else:
                    nom_home_api = f['teams']['home']['name']
                    nom_away_api = f['teams']['away']['name']
                    # Priorité : équipe_dom/ext stockées en DB (noms Odds API exacts)
                    # Fallback : fuzzy match si anciennes lignes sans ces colonnes
                    if eq_dom_log:
                        is_h = (equipe_pari == eq_dom_log)
                    else:
                        score_home = process.extractOne(equipe_pari, [nom_home_api])[1]
                        score_away = process.extractOne(equipe_pari, [nom_away_api])[1]
                        is_h = score_home > score_away
                    diff = (gh + h_val - ga) if is_h else (ga + h_val - gh)

                if diff > 0.25 + _EPS_AH:               mult, stat = cote - 1,         "WON"
                elif abs(diff - 0.25) < _EPS_AH:        mult, stat = (cote - 1) / 2,  "HALF-WON"
                elif abs(diff) < _EPS_AH:               mult, stat = 0,                "VOID"
                elif abs(diff + 0.25) < _EPS_AH:        mult, stat = -0.5,             "HALF-LOST"
                else:                                    mult, stat = -1.0,             "LOST"

                profit_reel = round(mult * mise_initiale, 2)

                async with db_lock:
                    await db_conn.execute(
                        "UPDATE paris_log SET statut=?, resultat=? WHERE id_match=? AND equipe=? AND handicap=?",
                        (stat, profit_reel, id_m, equipe_pari, h_val)
                    )
                    await db_conn.commit()
                log_info(f"🏁 Règlement : {equipe_pari} ({h_val}) -> {stat} ({profit_reel:+.2f}u)")

async def evaluer_impact_blessures(session, fixture_id, team_id, default_power=1.0):
    """Filtre H-24 : Vérifie le nombre de joueurs à l'infirmerie (fallback si pas de XI type)."""
    try:
        url = f"{URL_FOOTBALL}/injuries?fixture={fixture_id}&team={team_id}"
        res = await fetch_async(session, url, HEADERS_FB)

        if not res or not res.get('response'):
            return default_power

        nb_absents = len(res['response'])

        if nb_absents <= 2:
            return default_power
        else:
            malus = min((nb_absents - 2) * 0.05, 0.20)
            return default_power * (1.0 - malus)
    except Exception:
        return default_power


async def _injury_player_ids(session, fixture_id, team_id) -> set[str]:
    """IDs joueurs absents (blessure/suspension) pour ce fixture — cache mémoire."""
    key = (int(fixture_id), int(team_id))
    if key in _cache_injuries_ids:
        return _cache_injuries_ids[key]
    ids: set[str] = set()
    try:
        url = f"{URL_FOOTBALL}/injuries?fixture={fixture_id}&team={team_id}"
        res = await fetch_async(session, url, HEADERS_FB)
        for row in (res or {}).get("response") or []:
            pid = (row.get("player") or {}).get("id")
            if pid is not None:
                ids.add(str(pid))
    except Exception:
        ids = set()
    _cache_injuries_ids[key] = ids
    return ids


async def _xi_type_players_saison(session, team_id, saison_correcte) -> list[tuple[str, str]]:
    """Fallback : top-11 minutes saison (ligues CHAMPIONNATS)."""
    all_players_res = []
    page = 1
    try:
        while True:
            url_players = (
                f"{URL_FOOTBALL}/players?team={team_id}&season={saison_correcte}&page={page}"
            )
            res_players = await fetch_async(session, url_players, HEADERS_FB)
            if not res_players or not res_players.get("response"):
                break
            all_players_res.extend(res_players["response"])
            total_pages = res_players.get("paging", {}).get("total", 1)
            if page >= total_pages:
                break
            page += 1
    except Exception:
        return []

    if not all_players_res:
        return []

    champ_ids = {c["id"] for c in CHAMPIONNATS}
    player_minutes = []
    for p in all_players_res:
        p_info = p.get("player") or {}
        p_id = str(p_info.get("id") or "")
        if not p_id:
            continue
        p_name = (p_info.get("name") or p_id).strip()
        stats_league = next(
            (s for s in p.get("statistics") or [] if (s.get("league") or {}).get("id") in champ_ids),
            None,
        )
        mins = 0
        if stats_league and (stats_league.get("games") or {}).get("minutes"):
            mins = stats_league["games"]["minutes"] or 0
        player_minutes.append((p_id, p_name, mins))

    player_minutes.sort(key=lambda x: x[2], reverse=True)
    return [(p[0], p[1]) for p in player_minutes[:11]]


async def _xi_type_players_recent(
    session, team_id, saison_correcte, ligue_id: int
) -> list[tuple[str, str]]:
    """
    Top-11 minutes pondérées des N derniers FT de ligue (decay géométrique).
    Match le plus récent = poids 1, puis DECAY^1, DECAY^2, …
    """
    n = max(1, FOOT_XI_RECENT_N)
    decay = min(1.0, max(0.1, FOOT_XI_RECENT_DECAY))
    url_fx = (
        f"{URL_FOOTBALL}/fixtures?team={int(team_id)}&league={int(ligue_id)}"
        f"&season={int(saison_correcte)}&last={n}"
    )
    res_fx = await fetch_async(session, url_fx, HEADERS_FB)
    rows = (res_fx or {}).get("response") or []
    finished = []
    for item in rows:
        fx = item.get("fixture") or {}
        status = ((fx.get("status") or {}).get("short") or "").upper()
        if status not in _FINISHED_FX:
            continue
        fid = fx.get("id")
        dt = _parse_kickoff_dt(fx.get("date"))
        if fid is None or dt is None:
            continue
        finished.append((dt, int(fid)))
    finished.sort(key=lambda x: x[0], reverse=True)
    finished = finished[:n]
    if len(finished) < 3:
        return []

    weighted: dict[str, list] = {}  # pid -> [w_mins, name]
    for i, (_dt, fid) in enumerate(finished):
        w = decay ** i
        res_pl = await fetch_async(
            session, f"{URL_FOOTBALL}/fixtures/players?fixture={fid}", HEADERS_FB
        )
        for team_block in (res_pl or {}).get("response") or []:
            tinfo = team_block.get("team") or {}
            if int(tinfo.get("id") or 0) != int(team_id):
                continue
            for pl in team_block.get("players") or []:
                pinfo = pl.get("player") or {}
                pid = str(pinfo.get("id") or "")
                if not pid:
                    continue
                pname = (pinfo.get("name") or pid).strip()
                mins = 0
                for st in pl.get("statistics") or []:
                    g = st.get("games") or {}
                    if g.get("minutes") is not None:
                        mins = int(g["minutes"] or 0)
                        break
                if mins <= 0:
                    continue
                prev = weighted.get(pid)
                if prev is None:
                    weighted[pid] = [mins * w, pname]
                else:
                    prev[0] += mins * w
                    if pname:
                        prev[1] = pname

    if len(weighted) < 8:
        return []
    ranked = sorted(weighted.items(), key=lambda kv: kv[1][0], reverse=True)
    return [(pid, vals[1]) for pid, vals in ranked[:11]]


async def _xi_type_players(
    session, team_id, saison_correcte, ligue_id: int | None = None
) -> list[tuple[str, str]]:
    """
    XI type = 11 joueurs les plus utilisés.
    Si FOOT_XI_RECENT_N > 0 et ligue_id : minutes pondérées last-N (decay).
    Sinon / fallback : minutes saison CHAMPIONNATS.
    Cache (team_id, saison, ligue_id|0, mode).
    """
    use_recent = FOOT_XI_RECENT_N > 0 and ligue_id is not None
    key = (int(team_id), int(saison_correcte), int(ligue_id or 0), "recent" if use_recent else "saison")
    if key in _cache_xi_type:
        return _cache_xi_type[key]

    xi: list[tuple[str, str]] = []
    if use_recent:
        try:
            xi = await _xi_type_players_recent(
                session, team_id, saison_correcte, int(ligue_id)
            )
        except Exception:
            xi = []
    if len(xi) < 8:
        try:
            xi = await _xi_type_players_saison(session, team_id, saison_correcte)
        except Exception:
            xi = []

    _cache_xi_type[key] = xi
    return xi


async def _xi_type_player_ids(
    session, team_id, saison_correcte, ligue_id: int | None = None
) -> list[str]:
    return [p[0] for p in await _xi_type_players(session, team_id, saison_correcte, ligue_id)]


async def construire_xi_probable(
    session, fixture_id, team_id, saison_correcte, ligue_id: int | None = None
) -> list[dict]:
    """XI type − blessés/suspendus connus. Liste [{id, name}, ...] (peut être < 11)."""
    xi = await _xi_type_players(session, team_id, saison_correcte, ligue_id)
    if len(xi) < 8:
        return []
    injured = await _injury_player_ids(session, fixture_id, team_id)
    return [{"id": p_id, "name": name} for p_id, name in xi if p_id not in injured]


async def enregistrer_xi_probable_audit(
    session,
    fixture_id: int,
    team_id: int,
    equipe: str,
    adversaire: str,
    venue: str,
    ligue_nom: str,
    kickoff_iso: str,
    saison_correcte: int,
    ligue_id: int | None = None,
) -> None:
    """Persiste le XI probable à H-24 (une fois) pour comparaison ultérieure."""
    global _xi_audit_logue
    if not FOOT_XI_AUDIT_ACTIF:
        return
    if not _xi_audit_logue:
        _xi_audit_logue = True
        mode = (
            f"last-{FOOT_XI_RECENT_N} decay={FOOT_XI_RECENT_DECAY:g}"
            if FOOT_XI_RECENT_N > 0
            else "saison"
        )
        log_info(
            f"📋 Audit XI : compare probable vs officiel à H≤{FOOT_XI_AUDIT_HEURES_MAX:g}h "
            f"(Telegram avant KO ; tolérance {FOOT_XI_TOLERANCE} ; XI={mode})"
        )

    async with db_lock:
        async with db_conn.execute(
            "SELECT 1 FROM xi_audit WHERE fixture_id=? AND team_id=?",
            (int(fixture_id), int(team_id)),
        ) as cur:
            if await cur.fetchone():
                return

    probable = await construire_xi_probable(
        session, fixture_id, team_id, saison_correcte, ligue_id
    )
    if len(probable) < 8:
        return

    async with db_lock:
        await db_conn.execute(
            """INSERT OR IGNORE INTO xi_audit
               (fixture_id, team_id, equipe, adversaire, venue, ligue, kickoff,
                xi_probable, n_probable, notifie, timestamp_probable)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
            (
                int(fixture_id),
                int(team_id),
                equipe,
                adversaire,
                venue,
                ligue_nom,
                kickoff_iso,
                json.dumps(probable, ensure_ascii=False),
                len(probable),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        await db_conn.commit()


def _comparer_xi_probable_officiel(
    probable: list[dict], officiel: list[dict]
) -> tuple[int, int, int, list[str]]:
    """Retourne (n_probable, n_overlap, n_missing, noms_manquants)."""
    off_ids = {str(p.get("id")) for p in officiel if p.get("id") is not None}
    overlap = 0
    missing_names: list[str] = []
    for p in probable:
        pid = str(p.get("id") or "")
        if pid and pid in off_ids:
            overlap += 1
        else:
            missing_names.append(str(p.get("name") or pid))
    n_prob = len(probable)
    return n_prob, overlap, n_prob - overlap, missing_names


async def _stats_xi_audit_cumul() -> tuple[int, float, float]:
    """(n_équipes évaluées, % OK ≤ tolérance, overlap moyen / n_probable)."""
    async with db_lock:
        async with db_conn.execute(
            """SELECT COUNT(*),
                      AVG(CASE WHEN ok=1 THEN 1.0 ELSE 0.0 END),
                      AVG(CASE WHEN n_probable > 0
                               THEN 1.0 * n_overlap / n_probable ELSE NULL END)
               FROM xi_audit
               WHERE xi_officiel IS NOT NULL AND notifie=1"""
        ) as cur:
            row = await cur.fetchone()
    if not row or not row[0]:
        return 0, 0.0, 0.0
    n, pct_ok, avg_ov = row
    return int(n), float(pct_ok or 0.0), float(avg_ov or 0.0)


async def _lineups_officielles_par_equipe(
    session, fixture_id: int
) -> dict[int, list[dict]]:
    """team_id → [{id, name}, ...] startXI."""
    out: dict[int, list[dict]] = {}
    res = await fetch_async(
        session, f"{URL_FOOTBALL}/fixtures/lineups?fixture={fixture_id}", HEADERS_FB
    )
    for block in (res or {}).get("response") or []:
        try:
            tid = int((block.get("team") or {}).get("id") or 0)
        except (TypeError, ValueError):
            continue
        if not tid:
            continue
        starters = []
        for row in block.get("startXI") or []:
            pl = row.get("player") or {}
            pid = pl.get("id")
            if pid is None:
                continue
            starters.append({"id": str(pid), "name": (pl.get("name") or str(pid)).strip()})
        if starters:
            out[tid] = starters
    return out


async def verifier_xi_audit_async(session) -> int:
    """
    Quand la compo officielle sort (fenêtre avant KO) : compare au XI probable
    enregistré à H-24, Telegram une fois, stats cumulées.
    Retourne le nombre de matchs notifiés.
    """
    if not FOOT_XI_AUDIT_ACTIF:
        return 0

    async with db_lock:
        async with db_conn.execute(
            """SELECT fixture_id, team_id, equipe, adversaire, venue, ligue,
                      kickoff, xi_probable
               FROM xi_audit WHERE notifie=0"""
        ) as cur:
            rows = await cur.fetchall()

    if not rows:
        return 0

    now = datetime.now(timezone.utc)
    h_max = max(0.1, FOOT_XI_AUDIT_HEURES_MAX)
    h_min = max(0.0, FOOT_XI_AUDIT_HEURES_MIN)

    # Grouper par fixture
    par_fx: dict[int, list] = {}
    expires: list[tuple[int, int]] = []  # (fixture_id, team_id) trop tard sans lineup

    for row in rows:
        fixture_id, team_id, equipe, adversaire, venue, ligue, kickoff, xi_prob_json = row
        ko = _parse_kickoff_dt(kickoff)
        if ko is None:
            continue
        hrs = (ko - now).total_seconds() / 3600.0
        if hrs > h_max:
            continue
        if hrs < h_min:
            expires.append((int(fixture_id), int(team_id)))
            continue
        par_fx.setdefault(int(fixture_id), []).append(row)

    # Expirés sans notif : marquer pour ne pas reboucler
    if expires:
        async with db_lock:
            for fid, tid in expires:
                await db_conn.execute(
                    "UPDATE xi_audit SET notifie=2 WHERE fixture_id=? AND team_id=? AND notifie=0",
                    (fid, tid),
                )
            await db_conn.commit()

    n_notifies = 0
    for fixture_id, team_rows in par_fx.items():
        lineups = await _lineups_officielles_par_equipe(session, fixture_id)
        if not lineups:
            continue  # retry prochain cycle

        ko = _parse_kickoff_dt(team_rows[0][6])
        hrs = (ko - now).total_seconds() / 3600.0 if ko else 0.0
        ligue = team_rows[0][5] or "?"
        home_row = next((r for r in team_rows if r[4] == "home"), None)
        away_row = next((r for r in team_rows if r[4] == "away"), None)
        if home_row and away_row:
            titre = f"{home_row[2]} - {away_row[2]}"
        else:
            titre = f"{team_rows[0][2]} vs {team_rows[0][3]}"

        blocs_msg: list[str] = []
        ts_now = datetime.now(timezone.utc).isoformat()

        for row in team_rows:
            _fid, team_id, equipe, _adv, venue, _lg, _ko, xi_prob_json = row
            tid = int(team_id)
            officiel = lineups.get(tid)
            if not officiel:
                continue
            try:
                probable = json.loads(xi_prob_json or "[]")
            except json.JSONDecodeError:
                probable = []
            if not probable:
                continue

            n_prob, n_ov, n_miss, missing_names = _comparer_xi_probable_officiel(
                probable, officiel
            )
            ok = 1 if n_miss <= FOOT_XI_TOLERANCE else 0
            badge = "✅" if ok else "❌"
            miss_txt = ", ".join(missing_names[:5])
            if len(missing_names) > 5:
                miss_txt += f" (+{len(missing_names) - 5})"
            ligne = (
                f"*{equipe}* ({venue}) : {n_ov}/{n_prob} {badge}"
                + (f"\n  hors XI : {miss_txt}" if missing_names else "")
            )
            blocs_msg.append(ligne)

            async with db_lock:
                await db_conn.execute(
                    """UPDATE xi_audit
                       SET xi_officiel=?, n_probable=?, n_overlap=?, n_missing=?,
                           ok=?, notifie=1, timestamp_officiel=?
                       WHERE fixture_id=? AND team_id=?""",
                    (
                        json.dumps(officiel, ensure_ascii=False),
                        n_prob,
                        n_ov,
                        n_miss,
                        ok,
                        ts_now,
                        fixture_id,
                        tid,
                    ),
                )
                await db_conn.commit()

        if not blocs_msg:
            continue

        n_cum, pct_ok, avg_ov = await _stats_xi_audit_cumul()
        cumul = (
            f"📊 Cumul : {pct_ok:.0%} OK (≤{FOOT_XI_TOLERANCE} erreurs) | "
            f"overlap moy {avg_ov:.1%} (n={n_cum})"
            if n_cum
            else "📊 Cumul : première mesure"
        )
        msg = (
            f"👥 *Audit XI probable vs officiel*\n"
            f"🏟 {titre}\n"
            f"🏷 {ligue} | H-{hrs:.1f}\n\n"
            + "\n".join(blocs_msg)
            + f"\n\n{cumul}"
        )
        await envoyer_telegram_async(session, msg)
        log_info(f"📋 Audit XI notifié : {titre} (H-{hrs:.1f})")
        n_notifies += 1

    return n_notifies


async def evaluer_force_xi_probable(
    session,
    fixture_id,
    team_id,
    saison_correcte,
    default_power=1.0,
    ligue_id: int | None = None,
    kickoff_dt=None,
) -> tuple[float, str, bool]:
    """
    Proxy « compo probable » à H-24 (API lineups absente) :
    malus λ si des joueurs du XI type (minutes récentes) sont dans /injuries.
    Si FOOT_XI_MALUS_SKIP_ROTATION et calendrier congestionné → pas de malus blessures
    (rotation probable ; le malus calendrier s'applique à part).
    Retourne (force, détail, ok) — ok=False si XI type indisponible → fallback blessures.
    """
    global _xi_probable_logue
    if not FOOT_XI_PROBABLE_ACTIF:
        return default_power, "", False

    if not _xi_probable_logue:
        _xi_probable_logue = True
        mode = (
            f"last-{FOOT_XI_RECENT_N}×{FOOT_XI_RECENT_DECAY:g}"
            if FOOT_XI_RECENT_N > 0
            else "saison"
        )
        skip = "on" if FOOT_XI_MALUS_SKIP_ROTATION else "off"
        log_info(
            f"👥 XI probable H-24 : malus {FOOT_XI_MALUS_PAR_ABSENT:.0%}/titulaire "
            f"absent au-delà de {FOOT_XI_TOLERANCE} (cap {FOOT_XI_MALUS_MAX:.0%}) "
            f"| XI={mode} | skip-malus-rotation={skip} — live only"
        )

    # Skip malus blessures si rotation calendrier (coupe/congestion) — éviter double peine
    if FOOT_XI_MALUS_SKIP_ROTATION and kickoff_dt is not None and ligue_id is not None:
        past, future = await _calendrier_equipe_fenetre(session, team_id, kickoff_dt)
        raisons = _raisons_fatigue_equipe(past, future, kickoff_dt, ligue_id)
        if raisons:
            tag = raisons[0]
            return default_power, f"malus off (rotation: {tag})", True

    xi = await _xi_type_player_ids(session, team_id, saison_correcte, ligue_id)
    if len(xi) < 8:
        return default_power, "", False

    injured = await _injury_player_ids(session, fixture_id, team_id)
    if not injured:
        return default_power, "", True

    stars_out = sum(1 for p_id in xi if p_id in injured)
    tol = max(0, FOOT_XI_TOLERANCE)
    if stars_out <= tol:
        return default_power, "", True

    extra = stars_out - tol
    malus = min(extra * FOOT_XI_MALUS_PAR_ABSENT, FOOT_XI_MALUS_MAX)
    force = default_power * (1.0 - malus)
    detail = f"{stars_out} tit. XI absents (−{malus:.0%})"
    return force, detail, True


def _parse_kickoff_dt(raw) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


async def _calendrier_equipe_fenetre(
    session, team_id: int, kickoff_dt: datetime
) -> tuple[list, list]:
    """
    Fixtures toutes compétitions : FT passés + matchs à venir (fenêtre UEFA).
    Cache mémoire par (team_id, jour UTC) pour limiter le quota API.
    Retourne (past_rows, future_rows).
    """
    ko = _parse_kickoff_dt(kickoff_dt)
    if ko is None or not team_id:
        return [], []
    cache_key = (int(team_id), ko.strftime("%Y-%m-%d"))
    if cache_key in _cache_calendrier_equipe:
        cached = _cache_calendrier_equipe[cache_key]
        if isinstance(cached, tuple) and len(cached) == 2:
            return cached
        # Ancien format (liste past seule) — ignore, refetch
        _cache_calendrier_equipe.pop(cache_key, None)

    fenetre = max(1.0, FOOT_FATIGUE_FENETRE_J)
    cup_j = max(0.0, FOOT_FATIGUE_CUP_HEURES) / 24.0
    lookback = max(fenetre, cup_j, FOOT_FATIGUE_MIN_REPOS_J) + 1.0
    lookforward = cup_j + 1.0
    debut = (ko - timedelta(days=lookback)).strftime("%Y-%m-%d")
    fin = (ko + timedelta(days=lookforward)).strftime("%Y-%m-%d")
    url = (
        f"{URL_FOOTBALL}/fixtures?team={int(team_id)}"
        f"&from={debut}&to={fin}"
    )
    res = await fetch_async(session, url, HEADERS_FB)
    past: list = []
    future: list = []
    for item in (res or {}).get("response") or []:
        fx = item.get("fixture") or {}
        lg = item.get("league") or {}
        dt = _parse_kickoff_dt(fx.get("date"))
        if dt is None:
            continue
        try:
            lid = int(lg.get("id") or 0)
        except (TypeError, ValueError):
            lid = 0
        short = str(((fx.get("status") or {}).get("short") or "")).upper()
        row = {"date": dt, "ligue_id": lid, "fixture_id": fx.get("id"), "status": short}
        if dt < ko and short in _FINISHED_FX:
            past.append(row)
        elif dt > ko and short not in _FINISHED_FX:
            future.append(row)
    past.sort(key=lambda r: r["date"])
    future.sort(key=lambda r: r["date"])
    _cache_calendrier_equipe[cache_key] = (past, future)
    return past, future


def _raisons_fatigue_equipe(
    past_rows: list,
    future_rows: list,
    kickoff_dt: datetime,
    ligue_domestique_id: int | None,
) -> list[str]:
    """Règles congestion / repos / coupe avant & après — listes de raisons (vide = OK)."""
    raisons: list[str] = []
    ko = _parse_kickoff_dt(kickoff_dt)
    if ko is None:
        return raisons

    fenetre = max(1.0, FOOT_FATIGUE_FENETRE_J)
    debut_fen = ko - timedelta(days=fenetre)
    dans_fenetre = [r for r in past_rows if debut_fen <= r["date"] < ko]
    seuil_avant = max(1, FOOT_FATIGUE_MAX_MATCHS) - 1
    if len(dans_fenetre) >= seuil_avant:
        raisons.append(
            f"congestion {len(dans_fenetre)+1}e match/{fenetre:.0f}j"
        )

    if FOOT_FATIGUE_MIN_REPOS_J > 0 and past_rows:
        dernier = past_rows[-1]["date"]
        repos_j = (ko - dernier).total_seconds() / 86400.0
        if repos_j < FOOT_FATIGUE_MIN_REPOS_J:
            raisons.append(f"repos {repos_j:.1f}j < {FOOT_FATIGUE_MIN_REPOS_J:g}j")

    if FOOT_FATIGUE_CUP_ACTIF and FOOT_FATIGUE_CUP_HEURES > 0:
        cup_from = ko - timedelta(hours=FOOT_FATIGUE_CUP_HEURES)
        for r in past_rows:
            if r["date"] < cup_from:
                continue
            lid = r["ligue_id"]
            if lid in _UEFA_LIGUE_IDS and lid != ligue_domestique_id:
                heures = (ko - r["date"]).total_seconds() / 3600.0
                raisons.append(f"coupe UEFA il y a {heures:.0f}h")
                break

        cup_to = ko + timedelta(hours=FOOT_FATIGUE_CUP_HEURES)
        for r in future_rows:
            if r["date"] > cup_to:
                break
            lid = r["ligue_id"]
            if lid in _UEFA_LIGUE_IDS and lid != ligue_domestique_id:
                heures = (r["date"] - ko).total_seconds() / 3600.0
                raisons.append(f"coupe UEFA dans {heures:.0f}h")
                break

    return raisons


async def evaluer_force_rotation_calendrier(
    session, team_id: int, kickoff_dt, ligue_id: int, default_power: float = 1.0,
    inclure_fatigue: bool = True,
) -> tuple[float, str]:
    """
    Proxy composition avant lineups officielles :
    malus λ si fatigue (congestion/repos/coupe récente) ou coupe UEFA juste après.
    inclure_fatigue=False quand la fatigue a déjà fait sauter l'AH (sinon biais Under sur les totaux).
    Live only — BT sans fixtures UEFA.
    """
    global _xi_rotation_logue
    if not FOOT_XI_ROTATION_ACTIF:
        return default_power, ""

    if not _xi_rotation_logue:
        _xi_rotation_logue = True
        log_info(
            f"🔄 Rotation calendrier → λ : coupe après −{FOOT_XI_CUP_APRES_MALUS:.0%}, "
            f"fatigue −{FOOT_XI_FATIGUE_MALUS:.0%} "
            f"(fenêtre UEFA {FOOT_FATIGUE_CUP_HEURES:.0f}h) — live only"
        )

    past, future = await _calendrier_equipe_fenetre(session, team_id, kickoff_dt)
    raisons = _raisons_fatigue_equipe(past, future, kickoff_dt, ligue_id)
    if not raisons:
        return default_power, ""

    malus = 0.0
    tags: list[str] = []
    for r in raisons:
        if r.startswith("coupe UEFA dans"):
            malus = max(malus, FOOT_XI_CUP_APRES_MALUS)
            tags.append(r)
        elif inclure_fatigue and (
            r.startswith("coupe UEFA il y a") or r.startswith("congestion") or r.startswith("repos")
        ):
            malus = max(malus, FOOT_XI_FATIGUE_MALUS)
            tags.append(r)

    if malus <= 0:
        return default_power, ""

    malus = min(malus, FOOT_XI_MALUS_MAX)
    force = default_power * (1.0 - malus)
    return force, f"{', '.join(tags)} (−{malus:.0%})"


async def match_en_fatigue_ah(
    session, id_d: int, id_e: int, kickoff_dt, ligue_id: int
) -> tuple[bool, str]:
    """
    True si l'AH doit être skippé (fatigue). Totaux non concernés.
    Mode either : home OU away fatigué → skip.
    Inclut coupe UEFA récente ET à venir (rotation).
    """
    if not FOOT_FATIGUE_AH_ACTIF:
        return False, ""

    mode = FOOT_FATIGUE_AH_MODE if FOOT_FATIGUE_AH_MODE in ("either", "home", "away") else "either"
    checks: list[tuple[str, int]] = []
    if mode in ("either", "home"):
        checks.append(("dom", id_d))
    if mode in ("either", "away"):
        checks.append(("ext", id_e))

    details = []
    for label, tid in checks:
        past, future = await _calendrier_equipe_fenetre(session, tid, kickoff_dt)
        raisons = _raisons_fatigue_equipe(past, future, kickoff_dt, ligue_id)
        if raisons:
            details.append(f"{label}: {', '.join(raisons)}")

    if not details:
        return False, ""
    return True, " | ".join(details)


_SNAP_DERNIER: dict[tuple, tuple[float, float, float | None]] = {}
_SNAP_EVENTS_VUS: set[str] = set()
_SNAP_CHARGE = False


def limite_pinnacle(val) -> float | None:
    """Limite de mise Pinnacle si c'est un nombre fini > 0, sinon None."""
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x) or x <= 0:
        return None
    return x


def etat_snapshot(line, price, bet_limit) -> tuple[float, float, float | None]:
    return (round(float(line), 2), round(float(price), 3), limite_pinnacle(bet_limit))


def snapshot_doit_etre_ecrit(dernier, line, price, bet_limit) -> bool:
    """True si la ligne, la cote ou la limite Pinnacle a changé."""
    return dernier != etat_snapshot(line, price, bet_limit)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


async def _charger_dernier_snapshots() -> None:
    """Recharge le dernier prix connu par sélection (events à venir) après redémarrage."""
    global _SNAP_CHARGE
    if _SNAP_CHARGE:
        return
    _SNAP_CHARGE = True
    now_iso = _iso_utc(datetime.now(timezone.utc))
    async with db_lock:
        async with db_conn.execute(
            "SELECT event_id FROM odds_events WHERE kickoff > ?", (now_iso,)
        ) as cur:
            evts = [r[0] for r in await cur.fetchall()]
        for eid in evts:
            _SNAP_EVENTS_VUS.add(eid)
            async with db_conn.execute(
                """SELECT market, selection, line, price, bet_limit FROM odds_snapshots
                   WHERE event_id=? ORDER BY ts ASC""",
                (eid,),
            ) as cur:
                for mk, sel, line, price, bet_limit in await cur.fetchall():
                    _SNAP_DERNIER[(eid, mk, sel)] = etat_snapshot(line, price, bet_limit)


async def enregistrer_snapshots_ligue(ligue: dict, cotes) -> int:
    """
    Historise toutes les cotes Pinnacle pré-match de la ligue (spreads + totals).
    Une ligne par sélection si la ligne, la cote ou la limite change ; la 1re
    observation d'un event est marquée is_opening=1.
    """
    if not FOOT_SNAPSHOTS_ACTIF or not isinstance(cotes, list):
        return 0
    await _charger_dernier_snapshots()
    now = datetime.now(timezone.utc)
    now_iso = _iso_utc(now)
    rows, evt_rows = [], []
    n_pin_out, n_pin_lim = 0, 0
    for ev in cotes:
        eid = ev.get("id")
        ko = _parse_kickoff_dt(ev.get("commence_time"))
        if not eid or ko is None or ko <= now:
            continue
        pin = next((b for b in ev.get("bookmakers") or [] if b.get("key") == "pinnacle"), None)
        if not pin:
            continue
        hko = round((ko - now).total_seconds() / 3600.0, 3)
        nouveau = eid not in _SNAP_EVENTS_VUS
        _SNAP_EVENTS_VUS.add(eid)
        evt_rows.append((
            eid, ligue.get("key"), ligue.get("id"), ligue.get("nom"),
            ev.get("home_team"), ev.get("away_team"), _iso_utc(ko), now_iso, now_iso,
        ))
        for mkt in pin.get("markets") or []:
            mk = mkt.get("key")
            if mk not in ("spreads", "totals"):
                continue
            for o in mkt.get("outcomes") or []:
                try:
                    sel = str(o["name"])
                    line = round(float(o.get("point", 0)), 2)
                    price = round(float(o["price"]), 3)
                except (KeyError, TypeError, ValueError):
                    continue
                bet_limit = limite_pinnacle(o.get("bet_limit"))
                n_pin_out += 1
                if bet_limit is not None:
                    n_pin_lim += 1
                cle = (eid, mk, sel)
                if not snapshot_doit_etre_ecrit(_SNAP_DERNIER.get(cle), line, price, bet_limit):
                    continue
                _SNAP_DERNIER[cle] = etat_snapshot(line, price, bet_limit)
                rows.append((
                    eid, ligue.get("id"), mk, sel, line, price, now_iso, hko, int(nouveau), bet_limit,
                ))
    if n_pin_out and n_pin_lim == 0:
        logging.info(f"[SNAP] {ligue.get('nom')} : cotes Pinnacle sans bet_limit")
    if not evt_rows:
        return 0
    async with db_lock:
        await db_conn.executemany(
            """INSERT INTO odds_events
               (event_id, sport_key, ligue_id, ligue, home, away, kickoff, first_seen, last_seen)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(event_id) DO UPDATE SET kickoff=excluded.kickoff,
               last_seen=excluded.last_seen""",
            evt_rows,
        )
        if rows:
            await db_conn.executemany(
                """INSERT INTO odds_snapshots
                   (event_id, ligue_id, market, selection, line, price, ts, heures_avant_ko, is_opening, bet_limit)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                rows,
            )
        await db_conn.commit()
    return len(rows)


def _purger_snapshots_memoire() -> None:
    """Retire de la RAM les events dont le KO est passé (la DB garde l'historique)."""
    vus = {k[0] for k in _SNAP_DERNIER}
    if len(vus) < 2000:
        return
    _SNAP_DERNIER.clear()
    _SNAP_EVENTS_VUS.clear()
    global _SNAP_CHARGE
    _SNAP_CHARGE = False


async def ouverture_selection(event_id: str, market: str, selection: str):
    """(ligne, cote) de la 1re observation Pinnacle de la sélection, sinon (None, None)."""
    if not event_id:
        return None, None
    async with db_lock:
        async with db_conn.execute(
            """SELECT line, price FROM odds_snapshots
               WHERE event_id=? AND market=? AND selection=? ORDER BY ts ASC LIMIT 1""",
            (event_id, market, selection),
        ) as cur:
            row = await cur.fetchone()
    return (float(row[0]), float(row[1])) if row else (None, None)


def _handicap_selection(market: str, selection: str, line: float) -> float:
    """Ligne vue du parieur : plus grand = conditions plus généreuses pour la sélection."""
    if market == "totals":
        return -line if selection.lower() == "over" else line
    return line


async def evaluer_steam(event_id: str, market: str, selection: str, line: float, cote: float) -> dict:
    """
    Mouvement Pinnacle depuis la référence (snapshot ≥ FOOT_STEAM_FENETRE_MIN, sinon ouverture
    si ≥ FOOT_STEAM_MIN_AGE_MIN). move_pct > 0 = marché contre nous ; un changement de ligne
    compte FOOT_STEAM_PCT_PAR_QUART par 0.25 en plus du mouvement de prix.
    """
    vide = {
        "contre_nous": False, "avec_nous": False, "move_pct": 0.0,
        "reference": None, "actuelle": None, "age_min": 0, "block": False,
        "ligne_ref": None,
    }
    if not FOOT_STEAM_ACTIF or not event_id:
        return vide
    if market == "totals" and not FOOT_STEAM_TOTALS_ACTIF:
        return vide
    now = datetime.now(timezone.utc)
    lim_fen = _iso_utc(now - timedelta(minutes=FOOT_STEAM_FENETRE_MIN))
    async with db_lock:
        async with db_conn.execute(
            """SELECT line, price, ts FROM odds_snapshots
               WHERE event_id=? AND market=? AND selection=? AND ts<=?
               ORDER BY ts DESC LIMIT 1""",
            (event_id, market, selection, lim_fen),
        ) as cur:
            ref = await cur.fetchone()
        if ref is None:
            async with db_conn.execute(
                """SELECT line, price, ts FROM odds_snapshots
                   WHERE event_id=? AND market=? AND selection=?
                   ORDER BY ts ASC LIMIT 1""",
                (event_id, market, selection),
            ) as cur:
                ref = await cur.fetchone()
    if ref is None:
        return vide
    try:
        age_min = int((now - datetime.fromisoformat(ref[2])).total_seconds() / 60)
    except Exception:
        return vide
    if age_min < FOOT_STEAM_MIN_AGE_MIN:
        return {**vide, "age_min": age_min}
    line_ref, cote_ref = float(ref[0]), float(ref[1])
    if cote_ref <= 1.0 or cote <= 1.0:
        return {**vide, "age_min": age_min}
    delta_ligne = (
        _handicap_selection(market, selection, float(line))
        - _handicap_selection(market, selection, line_ref)
    )
    move_pct = (delta_ligne / 0.25) * FOOT_STEAM_PCT_PAR_QUART
    if abs(delta_ligne) < 1e-6:
        move_pct += (float(cote) - cote_ref) / cote_ref
    return {
        "contre_nous": move_pct >= FOOT_STEAM_WARN_PCT,
        "avec_nous": move_pct <= -FOOT_STEAM_WARN_PCT,
        "block": move_pct >= FOOT_STEAM_BLOCK_PCT,
        "move_pct": round(move_pct, 4),
        "reference": round(cote_ref, 3),
        "actuelle": round(float(cote), 3),
        "age_min": age_min,
        "ligne_ref": line_ref,
    }


def _filtre_steam_ah_ok(steam: dict, ev_final: float, ev_lo: float) -> tuple[bool, str]:
    """AH only. False = skip candidat. Soft warn → EV min + FOOT_STEAM_EV_EXTRA."""
    global _steam_logue
    if not FOOT_STEAM_ACTIF:
        return True, ""
    if not _steam_logue:
        _steam_logue = True
        log_info(
            f"📉 Steam (AH{' + totals' if FOOT_STEAM_TOTALS_ACTIF else ''}) : "
            f"ref {FOOT_STEAM_FENETRE_MIN} min (min {FOOT_STEAM_MIN_AGE_MIN}), "
            f"block ≥{FOOT_STEAM_BLOCK_PCT:.1%}, "
            f"+{FOOT_STEAM_EV_EXTRA:.1%} EV si warn ≥{FOOT_STEAM_WARN_PCT:.1%}"
        )
    if steam.get("block"):
        return False, (
            f"block {steam['move_pct']:+.1%} "
            f"({steam['reference']}→{steam['actuelle']})"
        )
    if steam.get("contre_nous"):
        besoin = ev_lo + FOOT_STEAM_EV_EXTRA
        if ev_final < besoin:
            return False, (
                f"edge insuffisant {steam['move_pct']:+.1%} "
                f"(EV {ev_final:.1%} < {besoin:.1%})"
            )
    return True, ""


async def evaluer_force_lineup(
    session, fixture_id, team_id, saison_correcte, default_power=1.0, ligue_id: int | None = None
):
    """Bouclier H-1 : Vérifie si les titulaires habituels sont bien sur le terrain."""
    try:
        url_lineup = f"{URL_FOOTBALL}/fixtures/lineups?fixture={fixture_id}&team={team_id}"
        res_lineup = await fetch_async(session, url_lineup, HEADERS_FB)

        if not res_lineup or not res_lineup.get('response'):
            return default_power

        current_starters = [str(player['player']['id']) for player in res_lineup['response'][0]['startXI']]
        xi_type = await _xi_type_player_ids(session, team_id, saison_correcte, ligue_id)
        if len(xi_type) < 8:
            return default_power

        stars_missing = sum(1 for p_id in xi_type if p_id not in current_starters)

        if stars_missing <= 2:
            return default_power
        else:
            malus = min((stars_missing - 2) * 0.05, 0.25)
            return default_power * (1.0 - malus)
    except Exception:
        return default_power

# ==========================================
# 🎯 4. ANALYSEUR HYBRIDE
# ==========================================
async def _marches_pending_sur_match(db_conn, id_match):
    """Marchés déjà couverts par un pari PENDING sur ce match (max 1 AH + 1 total)."""
    async with db_conn.execute(
        "SELECT ligue, equipe FROM paris_log WHERE id_match=? AND statut='PENDING'",
        (id_match,),
    ) as cur:
        rows = await cur.fetchall()
    bloques = set()
    for ligue_tag, equipe in rows:
        tag = ligue_tag or ""
        eq = (equipe or "").strip()
        if "[spreads]" in tag:
            bloques.add("spreads")
        elif "[totals]" in tag:
            bloques.add("totals")
        elif eq in ("Over", "Under"):
            bloques.add("totals")
        else:
            bloques.add("spreads")
    return bloques


def _pari_skip_foot(market_key, nom, h):
    return f"{market_key}|{nom}|{float(h):g}"


_SKIPS_BUFFER: dict[tuple[str, str], dict] = {}
_SKIPS_PRIS: list[tuple[str, str]] = []


def flush_skips_foot() -> int:
    """Écrit en une passe les refus et paris pris du cycle (CSV lu/écrit une seule fois)."""
    items = list(_SKIPS_BUFFER.values())
    pris = list(_SKIPS_PRIS)
    _SKIPS_BUFFER.clear()
    _SKIPS_PRIS.clear()
    if not skips_actif("FOOT") or (not items and not pris):
        return 0
    return enregistrer_skips_batch(FICHIER_SKIPS_FOOT, items, pris=pris, sport="FOOT")


def _skip_foot(id_m, m, ligue, market_key, nom, h, cote, ev_final, raison, home, away, detail=""):
    if not skips_actif("FOOT"):
        return
    edge = None if ev_final is None else float(ev_final) * 100.0
    pari = _pari_skip_foot(market_key, nom, h)
    _SKIPS_BUFFER[(str(id_m), pari)] = dict(
        sport="FOOT",
        id_match=str(id_m),
        pari=_pari_skip_foot(market_key, nom, h),
        raison=raison,
        cote_ref=cote,
        edge_pct=edge,
        kickoff=(m.get("fixture") or {}).get("date") or "",
        exterieur=away,
        domicile=home,
        ligue=ligue.get("nom") or "",
        marche=market_key,
        handicap=h,
        selection=nom,
        detail=detail,
        edge_min_pct=skips_edge_min_pct("FOOT"),
    )


_CACHE_MODELE: dict[int, dict] = {}
_XI_AUDIT_SNAPSHOT_MAX_H = 26.0


def _calculer_version_modele() -> str:
    import hashlib
    items = sorted((k, v) for k, v in os.environ.items() if k.startswith("FOOT_"))
    try:
        with open("foot_params_tuned.json", "rb") as f:
            tuned = f.read()
    except OSError:
        tuned = b""
    return "v26-" + hashlib.sha1(repr(items).encode() + tuned).hexdigest()[:8]


VERSION_MODELE = _calculer_version_modele()


def _phase_modele(hr: float) -> str:
    if hr <= 1.5:
        return "lineup"
    if hr < 6.0:
        return "meteo"
    return "base"


def _ttl_modele_h(hr: float) -> float:
    if hr <= 1.5:
        return 0.25
    if hr < 6.0:
        return min(1.0, FOOT_MODEL_TTL_H)
    if hr > 48.0:
        return FOOT_MODEL_TTL_H * 2.0
    return FOOT_MODEL_TTL_H


def _cache_modele_valide(entry: dict | None, hr: float) -> bool:
    if not entry or entry.get("phase") != _phase_modele(hr):
        return False
    age_h = (datetime.now(timezone.utc) - entry["ts"]).total_seconds() / 3600.0
    return age_h < _ttl_modele_h(hr)


async def _calculer_base_modele(session, m, ligue, saison_correcte, sos_map, sos_attack_map,
                                mot_map, m_dom_l, m_ext_l, hr, dt_obj) -> dict | None:
    """λ de base (xG venue + DC + motivation + météo) — mis en cache par match."""
    n_d = m['teams']['home']['name']
    id_d, id_e, id_m = m['teams']['home']['id'], m['teams']['away']['id'], m['fixture']['id']
    if not m_dom_l or not m_ext_l:
        return None

    res_lineups = await fetch_async(session, f"{URL_FOOTBALL}/fixtures/lineups?fixture={id_m}", HEADERS_FB)
    lineup_ok = bool(res_lineups and res_lineups.get('response'))

    if FOOT_XI_AUDIT_ACTIF and not lineup_ok and hr <= _XI_AUDIT_SNAPSHOT_MAX_H:
        n_e = m['teams']['away']['name']
        ko_iso = _iso_utc(dt_obj if dt_obj.tzinfo else dt_obj.replace(tzinfo=timezone.utc))
        await enregistrer_xi_probable_audit(
            session, id_m, id_d, n_d, n_e, "home", ligue["nom"], ko_iso, saison_correcte,
            ligue_id=ligue["id"],
        )
        await enregistrer_xi_probable_audit(
            session, id_m, id_e, n_e, n_d, "away", ligue["nom"], ko_iso, saison_correcte,
            ligue_id=ligue["id"],
        )

    ligue_avg_all = (m_dom_l + m_ext_l) / 2
    xg_d_home = await obtenir_xg_moyenne_async(session, id_d, ligue['id'], saison_correcte, sos_map, m_dom_l, venue='home', ligue_avg_def=m_ext_l, sos_attack_map=sos_attack_map)
    xg_e_away = await obtenir_xg_moyenne_async(session, id_e, ligue['id'], saison_correcte, sos_map, m_ext_l, venue='away', ligue_avg_def=m_dom_l, sos_attack_map=sos_attack_map)
    xg_d_all = await obtenir_xg_moyenne_async(session, id_d, ligue['id'], saison_correcte, sos_map, ligue_avg_all, venue='all', ligue_avg_def=ligue_avg_all, sos_attack_map=sos_attack_map)
    xg_e_all = await obtenir_xg_moyenne_async(session, id_e, ligue['id'], saison_correcte, sos_map, ligue_avg_all, venue='all', ligue_avg_def=ligue_avg_all, sos_attack_map=sos_attack_map)

    xg_d = fmc.melanger_venue(
        xg_d_home[0], xg_d_home[1], xg_d_all[0], xg_d_all[1], xg_d_home[2],
        m_dom_l, m_ext_l, ligue_avg_all,
    )
    xg_e = fmc.melanger_venue(
        xg_e_away[0], xg_e_away[1], xg_e_all[0], xg_e_all[1], xg_e_away[2],
        m_ext_l, m_dom_l, ligue_avg_all,
    )

    d_d = mot_map.get(id_d, 1.0) - 1
    d_e = mot_map.get(id_e, 1.0) - 1
    m_d, m_e = 1.0 + max(-0.25, min(0.25, d_d)), 1.0 + max(-0.25, min(0.25, d_e))

    L_A_base = xg_d[0] * m_d * xg_e[1] / m_dom_l
    L_B_base = xg_e[0] * m_e * xg_d[1] / m_ext_l

    dc = DC_PARAMS.get((ligue['id'], saison_correcte))
    if dc and id_d in dc['teams'] and id_e in dc['teams']:
        td, te = dc['teams'][id_d], dc['teams'][id_e]
        L_A_dc = td['attack'] * te['defense'] * dc['gamma']
        L_B_dc = te['attack'] * td['defense']
        w_dc = get_dc_xg_blend(ligue['id'])
        L_A_base = w_dc * L_A_dc + (1.0 - w_dc) * L_A_base
        L_B_base = w_dc * L_B_dc + (1.0 - w_dc) * L_B_base

    if hr < 6.0:
        vent, pluie = await obtenir_meteo(session, id_d, kickoff_dt=dt_obj)
        if vent > 25 or pluie > 5:
            L_A_base = appliquer_penalite_meteo(L_A_base, vent, pluie)
            L_B_base = appliquer_penalite_meteo(L_B_base, vent, pluie)
            log_info(f"⛈️ Alerte Météo ({n_d}) : Vent {vent:.1f}km/h | Pluie {pluie}mm. xG réduits.")

    L_A_base, L_B_base = max(0.4, L_A_base), max(0.4, L_B_base)
    return {
        "ts": datetime.now(timezone.utc), "phase": _phase_modele(hr),
        "L_A_base": L_A_base, "L_B_base": L_B_base, "lineup_ok": lineup_ok,
        "mat_prelim": generer_matrice_dixon(L_A_base, L_B_base, ligue['id'], saison_correcte),
        "adj": None,
    }


async def _calculer_ajustements(session, m, ligue, saison_correcte, hr, dt_obj, base: dict) -> dict:
    """Fatigue, XI probable, rotation, compo officielle → multiplicateurs λ plafonnés."""
    n_d, n_e = m['teams']['home']['name'], m['teams']['away']['name']
    id_d, id_e, id_m = m['teams']['home']['id'], m['teams']['away']['id'], m['fixture']['id']

    skip_ah_fatigue, detail_fatigue = False, ""
    if FOOT_FATIGUE_AH_ACTIF:
        skip_ah_fatigue, detail_fatigue = await match_en_fatigue_ah(
            session, id_d, id_e, dt_obj, ligue['id']
        )
        if skip_ah_fatigue:
            log_info(f"😴 Skip AH fatigue {n_d}-{n_e} : {detail_fatigue}")

    note_xi = ""
    if FOOT_XI_PROBABLE_ACTIF:
        force_xi_d, det_d, ok_d = await evaluer_force_xi_probable(
            session, id_m, id_d, saison_correcte, ligue_id=ligue["id"], kickoff_dt=dt_obj,
        )
        force_xi_e, det_e, ok_e = await evaluer_force_xi_probable(
            session, id_m, id_e, saison_correcte, ligue_id=ligue["id"], kickoff_dt=dt_obj,
        )
        parts = [p for p in (f"Dom {det_d}" if det_d else "", f"Ext {det_e}" if det_e else "") if p]
        if parts:
            note_xi = " | ".join(parts)
            log_info(f"👥 XI probable {n_d}-{n_e} : {note_xi}")
        force_blessure_d = force_xi_d if ok_d else await evaluer_impact_blessures(session, id_m, id_d)
        force_blessure_e = force_xi_e if ok_e else await evaluer_impact_blessures(session, id_m, id_e)
    else:
        force_blessure_d = await evaluer_impact_blessures(session, id_m, id_d)
        force_blessure_e = await evaluer_impact_blessures(session, id_m, id_e)

    note_rot = ""
    force_rot_d = force_rot_e = 1.0
    if FOOT_XI_ROTATION_ACTIF:
        force_rot_d, det_rot_d = await evaluer_force_rotation_calendrier(
            session, id_d, dt_obj, ligue["id"], inclure_fatigue=not skip_ah_fatigue,
        )
        force_rot_e, det_rot_e = await evaluer_force_rotation_calendrier(
            session, id_e, dt_obj, ligue["id"], inclure_fatigue=not skip_ah_fatigue,
        )
        parts = [p for p in (f"Dom {det_rot_d}" if det_rot_d else "", f"Ext {det_rot_e}" if det_rot_e else "") if p]
        if parts:
            note_rot = " | ".join(parts)
            log_info(f"🔄 Rotation λ {n_d}-{n_e} : {note_rot}")

    mult_d = fmc.plafonner_mult(force_blessure_d * force_rot_d)
    mult_e = fmc.plafonner_mult(force_blessure_e * force_rot_e)

    alerte_lineup_text, bump_rotation, compo_appliquee = "", 0.0, False
    if base["lineup_ok"] and hr <= 1.5:
        force_lineup_d = await evaluer_force_lineup(session, id_m, id_d, saison_correcte, ligue_id=ligue["id"])
        force_lineup_e = await evaluer_force_lineup(session, id_m, id_e, saison_correcte, ligue_id=ligue["id"])
        if force_lineup_d <= 0.90 or force_lineup_e <= 0.90:
            # Compo officielle = vérité : remplace blessures + rotation (pas de double comptage)
            mult_d = fmc.plafonner_mult(force_lineup_d)
            mult_e = fmc.plafonner_mult(force_lineup_e)
            bump_rotation, compo_appliquee = 0.02, True
            alerte_lineup_text = f"🔄 ROTATION MASSIVE DÉTECTÉE (Dom: {force_lineup_d:.2f}x | Ext: {force_lineup_e:.2f}x)"

    notes = []
    if note_xi and not compo_appliquee:
        notes.append(f"👥 XI probable : {note_xi}")
    if note_rot and not compo_appliquee:
        notes.append(f"🔄 Rotation calendrier : {note_rot}")
    if notes:
        extra = "\n".join(notes)
        alerte_lineup_text = f"{alerte_lineup_text}\n{extra}" if alerte_lineup_text else extra

    if mult_d == 1.0 and mult_e == 1.0:
        mat = base["mat_prelim"]
    else:
        mat = generer_matrice_dixon(
            max(0.4, base["L_A_base"] * mult_d), max(0.4, base["L_B_base"] * mult_e),
            ligue['id'], saison_correcte,
        )
    return {
        "mat": mat, "mult_d": mult_d, "mult_e": mult_e,
        "skip_ah_fatigue": skip_ah_fatigue, "detail_fatigue": detail_fatigue,
        "bump_rotation": bump_rotation, "alerte_lineup_text": alerte_lineup_text,
    }


async def analyser_un_match(session, m, ligue, saison_correcte, sos_map, sos_attack_map, mot_map, luck_map, m_dom_l, m_ext_l, cotes_data):
    n_d, n_e = m['teams']['home']['name'], m['teams']['away']['name']
    id_m = m['fixture']['id']

    dt_obj = datetime.fromisoformat(m['fixture']['date'].replace('Z', '+00:00'))
    hr = (dt_obj - datetime.now(dt_obj.tzinfo)).total_seconds() / 3600
    cache_heures_matchs[id_m] = dt_obj

    if hr < FOOT_SCAN_HEURES_MIN:
        return
    if FOOT_SCAN_HEURES_MAX > 0 and hr > FOOT_SCAN_HEURES_MAX:
        return

    # poids_dyn : uniquement si shrink AH désactivé (legacy) — même courbe que backtest
    poids_dyn = 0.10 + 0.20 * min(1.0, (hr - 0.9) / (36.0 - 0.9))
    hko_label = f"🟢 H-{hr:.1f}"

    n_d_m = NAME_MAPPING.get(n_d, n_d)
    n_e_m = NAME_MAPPING.get(n_e, n_e)
    match_o = next((c for c in cotes_data if (process.extractOne(n_d_m, [c['home_team']])[1] + process.extractOne(n_e_m, [c['away_team']])[1])/2 > 85), None)
    if not match_o:
        return
    pinnacle = next((b for b in match_o['bookmakers'] if b['key'] == 'pinnacle'), None)
    if not pinnacle or not pinnacle.get('markets'):
        return
    event_id = match_o.get('id')
    home_team_odds = match_o['home_team']
    away_team_odds = match_o['away_team']

    entry = _CACHE_MODELE.get(id_m)
    if not _cache_modele_valide(entry, hr):
        entry = await _calculer_base_modele(
            session, m, ligue, saison_correcte, sos_map, sos_attack_map,
            mot_map, m_dom_l, m_ext_l, hr, dt_obj,
        )
        if entry is None:
            return
        _CACHE_MODELE[id_m] = entry

    mat_preliminaire = entry["mat_prelim"]
    match_potentiel = False
    for market in pinnacle['markets']:
        mk = market['key']
        if mk not in ('spreads', 'totals') or not _marche_autorise(mk, ligue['id']):
            continue
        for out in market.get('outcomes', []):
            try:
                h_p, c_p = float(out.get('point', 0)), float(out['price'])
                if mk == 'spreads':
                    ev_p = calculer_ev_ah(mat_preliminaire, h_p, out['name'] == home_team_odds, c_p)
                else:
                    ev_p = calculer_ev_total_asiatique(mat_preliminaire, h_p, out['name'].lower() == 'over', c_p)
                if ev_p > -0.05:
                    match_potentiel = True
                    break
            except Exception:
                continue
        if match_potentiel:
            break
    if not match_potentiel:
        return

    if entry["adj"] is None:
        entry["adj"] = await _calculer_ajustements(session, m, ligue, saison_correcte, hr, dt_obj, entry)
    adj = entry["adj"]
    mat_actif = adj["mat"]
    bump_rotation = adj["bump_rotation"]
    skip_ah_fatigue = adj["skip_ah_fatigue"]
    alerte_lineup_text = adj["alerte_lineup_text"]
    lineup_ok = entry["lineup_ok"]
    lambda_dom = entry["L_A_base"] * adj["mult_d"]
    lambda_ext = entry["L_B_base"] * adj["mult_e"]
    _, _, tier = get_cible_clv_ligue(ligue['id'])

    async with db_lock:
        marches_bloques = await _marches_pending_sur_match(db_conn, id_m)
        n_ah_saison = 0
        if FOOT_P1_AH and FOOT_AH_MAX_LIGUE_SAISON > 0:
            n_ah_saison = await compter_ah_ligue_saison(db_conn, ligue['nom'], saison_correcte)

    candidats = []
    for market in pinnacle['markets']:
        market_key = market['key']
        if market_key not in ('spreads', 'totals'):
            continue
        if not _marche_autorise(market_key, ligue['id']) or market_key in marches_bloques:
            continue
        if (
            market_key == 'spreads' and FOOT_P1_AH and FOOT_AH_MAX_LIGUE_SAISON > 0
            and n_ah_saison >= FOOT_AH_MAX_LIGUE_SAISON
        ):
            continue
        outcomes = market['outcomes']
        ev_lo, ev_hi = _bornes_ev_marche(market_key, ligue, bump_rotation)

        for out in outcomes:
            h, cote, nom = float(out['point']), float(out['price']), out['name']
            if cote < 1.70:
                continue

            if market_key == 'spreads' and skip_ah_fatigue:
                _skip_foot(
                    id_m, m, ligue, market_key, nom, h, cote, None,
                    "FATIGUE", home_team_odds, away_team_odds, detail=adj["detail_fatigue"],
                )
                continue

            async with db_lock:
                async with db_conn.execute(
                    "SELECT 1 FROM paris_log WHERE id_match=? AND equipe=? AND handicap=?",
                    (id_m, nom, h)
                ) as cursor:
                    if await cursor.fetchone():
                        continue

            if market_key == 'spreads':
                partner = next(
                    (float(o['price']) for o in outcomes
                     if o['name'] != nom and abs(float(o.get('point', 0)) + h) < 0.01),
                    None,
                )
            else:
                partner = next(
                    (float(o['price']) for o in outcomes
                     if o['name'] != nom and abs(float(o.get('point', 0)) - h) < 0.01),
                    None,
                )
            cote_nv, _partner_ok = fmc.cote_novig(cote, partner, cote_fair_2way)

            if market_key == 'spreads':
                is_h_odds = (nom == home_team_odds)
                ev_modele = calculer_ev_ah(mat_actif, h, is_h_odds, cote)
                ev_pinnacle = calculer_ev_ah(mat_actif, h, is_h_odds, cote_nv)
                p_brut = calculer_prob_modele_pari(mat_actif, 'spreads', h, is_h_odds=is_h_odds)
                p_fin = p_brut
                if FOOT_CALIB_AH and p_brut is not None:
                    p_cal = appliquer_calibrateur_ah(ligue['id'], p_brut, _CALIB_AH_STORE)
                    if p_cal != p_brut:
                        ev_modele = fmc.ajuster_ev(ev_modele, p_brut, p_cal)
                        p_fin = p_cal
                if FOOT_AH_MAX_DESACCORD > 0 and fmc.desaccord(p_fin, cote_nv) > FOOT_AH_MAX_DESACCORD:
                    _skip_foot(
                        id_m, m, ligue, "spreads", nom, h, cote, None,
                        "DESACCORD", home_team_odds, away_team_odds,
                        detail=f"modèle {p_fin:.1%} vs Pin {1/cote_nv:.1%}",
                    )
                    continue
                if FOOT_AH_SHRINK_ACTIF:
                    p_s = fmc.shrink_p(p_fin, cote_nv, FOOT_AH_SHRINK_W)
                    ev_final = fmc.ajuster_ev(ev_modele, p_fin, p_s)
                    p_fin = p_s
                else:
                    ev_final = (ev_modele * poids_dyn) + (ev_pinnacle * (1 - poids_dyn))
                market_label = "🏆 HANDICAP"
                pari_display = f"{nom} ({h:+g})"
            else:
                is_over = nom.lower() == 'over'
                ev_modele = calculer_ev_total_asiatique(mat_actif, h, is_over, cote)
                ev_pinnacle = calculer_ev_total_asiatique(mat_actif, h, is_over, cote_nv)
                p_brut = calculer_prob_modele_pari(mat_actif, 'totals', h, is_over=is_over)
                ev_final, p_fin, raison = fmc.evaluer_candidat_totals(ev_modele, p_brut, cote, cote_nv)
                if ev_final is None:
                    _skip_foot(
                        id_m, m, ligue, "totals", nom, h, cote, None,
                        raison, home_team_odds, away_team_odds,
                        detail=f"modèle {p_brut:.1%} vs Pin {1/cote_nv:.1%}",
                    )
                    continue
                market_label = "⚽ TOTAL"
                pari_display = f"{nom} {h:g}"

            if ev_lo <= ev_final <= ev_hi:
                steam = await evaluer_steam(event_id, market_key, nom, h, cote)
                ok_steam, raison_steam = _filtre_steam_ah_ok(steam, ev_final, ev_lo)
                if not ok_steam:
                    log_info(f"🚫 Steam skip {n_d}-{n_e} {pari_display} : {raison_steam}")
                    _skip_foot(
                        id_m, m, ligue, market_key, nom, h, cote, ev_final,
                        "STEAM", home_team_odds, away_team_odds, detail=raison_steam,
                    )
                    continue
                kelly = fmc.kelly_final(ev_final, cote)
                mise_u = min(round((kelly * 100) * KELLY_COURANT, 2), 5.0)
                if mise_u >= 0.1:
                    candidats.append({
                        'ev_final': ev_final, 'ev_modele': ev_modele, 'ev_pinnacle': ev_pinnacle,
                        'h': h, 'cote': cote, 'nom': nom, 'mise_u': mise_u,
                        'p_modele': p_fin, 'p_brut': p_brut, 'p_novig': 1.0 / cote_nv,
                        'market_key': market_key, 'market_label': market_label,
                        'pari_display': pari_display,
                    })
                else:
                    _skip_foot(
                        id_m, m, ligue, market_key, nom, h, cote, ev_final,
                        "KELLY", home_team_odds, away_team_odds,
                    )
            else:
                _skip_foot(
                    id_m, m, ligue, market_key, nom, h, cote, ev_final,
                    "EV_HORS_BANDE", home_team_odds, away_team_odds,
                )

    if not candidats:
        return

    par_marche: dict = {}
    for c in candidats:
        mk = c['market_key']
        if mk not in par_marche or c['ev_final'] > par_marche[mk]['ev_final']:
            par_marche[mk] = c

    badge = "✅ *XI CONFIRMÉ*" if lineup_ok else "⏳ *Compo Probable*"
    rotation_note = f"\n⚠️ {alerte_lineup_text}" if alerte_lineup_text else ""
    paris_pris = 0

    pris_keys = {_pari_skip_foot(c["market_key"], c["nom"], c["h"]) for c in par_marche.values()}
    for c in candidats:
        if _pari_skip_foot(c["market_key"], c["nom"], c["h"]) not in pris_keys:
            _skip_foot(
                id_m, m, ligue, c["market_key"], c["nom"], c["h"], c["cote"], c["ev_final"],
                "SELECTION", home_team_odds, away_team_odds,
            )

    for best in par_marche.values():
        if best['market_key'] == 'spreads' and FOOT_P1_AH and FOOT_AH_MAX_LIGUE_SAISON > 0:
            async with db_lock:
                n_ah_saison = await compter_ah_ligue_saison(db_conn, ligue['nom'], saison_correcte)
            if n_ah_saison >= FOOT_AH_MAX_LIGUE_SAISON:
                log_info(f"Skip AH {ligue['nom']} {n_d}-{n_e}: cap saison {n_ah_saison}/{FOOT_AH_MAX_LIGUE_SAISON}")
                continue

        h, cote, nom = best['h'], best['cote'], best['nom']
        ev_final = best['ev_final']
        ev_modele, ev_pinnacle = best['ev_modele'], best['ev_pinnacle']
        mise_u, p_modele = best['mise_u'], best['p_modele']
        ligne_ouv, cote_ouv = await ouverture_selection(event_id, best['market_key'], nom)

        async with db_lock:
            if best['market_key'] in await _marches_pending_sur_match(db_conn, id_m):
                log_info(f"Skip {best['market_key']} {n_d}-{n_e}: pari {best['market_key']} déjà PENDING")
                continue
            ligue_tag = f"{ligue['nom']} [{best['market_key']}]"
            cur = await db_conn.execute("""INSERT OR IGNORE INTO paris_log
                (id_match, equipe, handicap, cote_prise, mise, edge_detecte, p_modele, ligue,
                 is_lineup_official, timestamp, equipe_dom, equipe_ext, kickoff,
                 event_id, marche, heures_avant_ko, cote_ouverture, ligne_ouverture,
                 p_novig_prise, p_brut, ev_modele, lambda_dom, lambda_ext, tier, version_modele)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (id_m, nom, h, cote, mise_u, round(ev_final, 4), round(p_modele, 4), ligue_tag,
                 int(lineup_ok), datetime.now().isoformat(),
                 home_team_odds, away_team_odds, m['fixture']['date'],
                 event_id, best['market_key'], round(hr, 2), cote_ouv, ligne_ouv,
                 round(best['p_novig'], 4), round(best['p_brut'], 4), round(ev_modele, 4),
                 round(lambda_dom, 3), round(lambda_ext, 3), tier, VERSION_MODELE))
            await db_conn.commit()
            if cur.rowcount == 0:
                log_info(f"Skip {best['market_key']} {n_d}-{n_e}: doublon DB ignoré")
                continue
            marches_bloques.add(best['market_key'])
        _SKIPS_PRIS.append((str(id_m), _pari_skip_foot(best["market_key"], best["nom"], best["h"])))

        msg = (f"🎯 *SIGNAL [{ligue['nom']}] {best['market_label']}*\n"
               f"🏟️ {n_d} - {n_e}\n{badge} | {hko_label}{rotation_note}\n"
               f"💎 Pari : *{best['pari_display']}* @ {cote:.2f}\n"
               f"🔥 Value : *+{ev_final:.1%}* (Mod: {ev_modele:+.1%} | Pin: {ev_pinnacle:+.1%})\n"
               f"📊 Prob. finale : *{p_modele:.1%}* (fair @ {1/p_modele:.2f})\n"
               f"📏 Mise Kelly : *{mise_u} u*")
        await envoyer_telegram_async(session, msg)

        pari_market = next((mkt for mkt in pinnacle['markets'] if mkt['key'] == best['market_key']), None)
        if pari_market and not _trouver_outcome_clv(
            pari_market, nom, h, best['market_key'], home_team_odds, away_team_odds
        ):
            log_info(
                f"⚠️ [CLV] Piste non résolue à la prise : {nom} {h:g} — "
                f"{home_team_odds} vs {away_team_odds} (vérifier avant H-1h)"
            )
        paris_pris += 1

    if paris_pris:
        await exporter_historique_csv()

# ==========================================
# 🚀 5. FONCTIONS MATHS & xG
# ==========================================
def _moyenne_map(d: dict, defaut: float) -> float:
    vals = [float(v) for v in (d or {}).values() if v]
    return float(np.mean(vals)) if vals else defaut


async def obtenir_xg_moyenne_async(session, team_id, l_id, saison_actuelle, sos_map, ligue_avg, venue='all', ligue_avg_def=None, sos_attack_map=None):
    """
    Moteur Hybride (parité backtest reconstruire_xg_equipe) :
    15 derniers matchs de la venue sur N + N-1, tri chronologique, repli venue 'all'
    si < 5 matchs, normalisation SoS sur la moyenne toutes venues, décroissance
    temporelle et shrinkage bayésien n_prior.
    Retourne (xg_off, xg_def, n_matchs_utilises).
    """
    if ligue_avg_def is None:
        ligue_avg_def = ligue_avg
    ttl = max(1800.0, FOOT_MODEL_TTL_H * 1800.0)
    url_n = f"{URL_FOOTBALL}/fixtures?team={team_id}&league={l_id}&season={saison_actuelle}&status=FT"
    data_n = await fetch_cached(session, url_n, HEADERS_FB, ttl)
    matchs_n = data_n['response'] if data_n else []

    def _filtre(ms):
        if venue == 'home':
            return [m for m in ms if m['teams']['home']['id'] == team_id]
        if venue == 'away':
            return [m for m in ms if m['teams']['away']['id'] == team_id]
        return list(ms)

    matchs_totaux = list(matchs_n)
    if len(_filtre(matchs_n)) < 15:
        url_prev = f"{URL_FOOTBALL}/fixtures?team={team_id}&league={l_id}&season={saison_actuelle - 1}&status=FT"
        data_prev = await fetch_cached(session, url_prev, HEADERS_FB, ttl * 4)
        if data_prev and data_prev.get('response'):
            matchs_totaux = data_prev['response'] + matchs_totaux
    matchs_totaux.sort(key=lambda m: m['fixture'].get('date') or "")
    matchs_a_analyser = _filtre(matchs_totaux)[-15:]

    if len(matchs_a_analyser) < 5 and venue != 'all':
        la_all = (ligue_avg + ligue_avg_def) / 2
        return await obtenir_xg_moyenne_async(
            session, team_id, l_id, saison_actuelle, sos_map, la_all, venue='all',
            ligue_avg_def=la_all, sos_attack_map=sos_attack_map,
        )
    if len(matchs_a_analyser) < 5:
        return (ligue_avg * 0.85, (ligue_avg_def or ligue_avg) * 1.25, len(matchs_a_analyser))

    tp, tc, tw = 0.0, 0.0, 0.0
    ALPHA_DEGRADATION = 0.80
    maintenant_utc = datetime.now(timezone.utc)
    _att_map = sos_attack_map if sos_attack_map else sos_map
    base_def = _moyenne_map(sos_map, ligue_avg)
    base_att = _moyenne_map(_att_map, ligue_avg)

    for i, m in enumerate(matchs_a_analyser):
        f_id = m['fixture']['id']
        async with db_lock:
            async with db_conn.execute("SELECT xg_p, xg_c, is_xg FROM xg_cache WHERE cle=?", (f"xg_{f_id}_{team_id}",)) as cursor:
                db_res = await cursor.fetchone()

        cache_valide = db_res and (db_res[2] == 1 or l_id in LIGUES_SANS_XG)
        if cache_valide:
            p, c = db_res[0], db_res[1]
        else:
            is_h_team = (m['teams']['home']['id'] == team_id)
            p = float(m['goals']['home'] or 0) if is_h_team else float(m['goals']['away'] or 0)
            c = float(m['goals']['away'] or 0) if is_h_team else float(m['goals']['home'] or 0)
            used_real_xg = False
            if l_id not in LIGUES_SANS_XG:
                stats = await fetch_async(session, f"{URL_FOOTBALL}/fixtures/statistics?fixture={f_id}", HEADERS_FB)
                if stats and stats.get('response'):
                    for team_stat in stats['response']:
                        xg_raw = next(
                            (s['value'] for s in team_stat['statistics'] if s['type'] == 'expected_goals'),
                            None
                        )
                        try:
                            xg_val = float(xg_raw) if xg_raw not in (None, 'null', '', 'None') else None
                        except (TypeError, ValueError):
                            xg_val = None
                        if xg_val is not None:
                            if team_stat['team']['id'] == team_id:
                                p = xg_val
                            else:
                                c = xg_val
                            used_real_xg = True
            async with db_lock:
                await db_conn.execute(
                    "INSERT OR REPLACE INTO xg_cache (cle, xg_p, xg_c, is_xg, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (f"xg_{f_id}_{team_id}", p, c, int(used_real_xg), datetime.now().isoformat())
                )
                await db_conn.commit()

        try:
            match_date = datetime.fromisoformat(m['fixture']['date'].replace('Z', '+00:00'))
            days_ago = max(0, (maintenant_utc - match_date).days)
        except Exception:
            days_ago = (len(matchs_a_analyser) - 1 - i) * 7
        weight = np.exp(-xg_decay_rate(l_id) * days_ago)
        if m['league']['season'] < saison_actuelle:
            weight *= ALPHA_DEGRADATION

        opp_id = m['teams']['away']['id'] if m['teams']['home']['id'] == team_id else m['teams']['home']['id']
        ratio_def = max(0.6, min(1.6, sos_map.get(opp_id, base_def) / (base_def or 1)))
        ratio_att = max(0.6, min(1.6, _att_map.get(opp_id, base_att) / (base_att or 1)))
        tp += (p / ratio_def) * weight
        tc += (c / ratio_att) * weight
        tw += weight

    xg_off_brut = tp / tw
    xg_def_brut = tc / tw
    n = len(matchs_a_analyser)
    w_equipe = n / (n + get_n_prior(l_id))
    xg_off = w_equipe * xg_off_brut + (1.0 - w_equipe) * ligue_avg
    xg_def = w_equipe * xg_def_brut + (1.0 - w_equipe) * ligue_avg_def
    return (xg_off, xg_def, n)


def _fusionner_groupes_standings(groupes: list) -> list:
    """Toutes les poules / conférences / phases (MLS, splits) → 1 entrée par équipe (max matchs)."""
    par_equipe: dict = {}
    for grp in groupes or []:
        for t in grp or []:
            tid = (t.get('team') or {}).get('id')
            if tid is None:
                continue
            prev = par_equipe.get(tid)
            if prev is None or (t['all']['played'] or 0) > (prev['all']['played'] or 0):
                par_equipe[tid] = t
    return sorted(par_equipe.values(), key=lambda t: t.get('points') or 0, reverse=True)


def _moyennes_venue_standings(standings: list) -> tuple[float | None, float | None, int]:
    n_home = sum(t['home']['played'] or 0 for t in standings)
    n_away = sum(t['away']['played'] or 0 for t in standings)
    if not n_home or not n_away:
        return None, None, 0
    m_dom = sum(t['home']['goals']['for'] or 0 for t in standings) / n_home
    m_ext = sum(t['away']['goals']['for'] or 0 for t in standings) / n_away
    return m_dom, m_ext, n_home


async def actualiser_stats_ligue(session, ligue_cfg, season):
    cle = f"{ligue_cfg['id']}_{season}"
    if cle in cache_standings and datetime.now(timezone.utc) < cache_standings[cle]['expire']:
        return cache_standings[cle]['data']

    mois = datetime.now().month
    is_euro = ligue_cfg['id'] not in LIGUES_SANS_PAUSE_ETE
    if is_euro and mois in (6, 7):
        log_info(f"💤 {ligue_cfg['nom']} : off-season. Ignorée jusqu'en août.")
        return None

    async def _fetch_standings(s):
        url = f"{URL_FOOTBALL}/standings?league={ligue_cfg['id']}&season={s}"
        response = await fetch_async(session, url, HEADERS_FB)
        if not response or not response.get('response'):
            return None
        league_data = response['response'][0].get('league', {})
        fusion = _fusionner_groupes_standings(league_data.get('standings') or [])
        return fusion or None

    try:
        standings = await _fetch_standings(season)
        saison_utilisee = season
        if standings is None:
            standings = await _fetch_standings(season - 1)
            saison_utilisee = season - 1
            if standings is not None:
                log_info(f"⚠️ {ligue_cfg['nom']} : saison {season} vide — utilisation de la saison {season-1}.")
            else:
                log_info(f"❌ {ligue_cfg['nom']} : aucune donnée standings pour {season} ni {season-1}.")
                return None

        if len(standings) < 8:
            log_info(f"⚠️ {ligue_cfg['nom']} : classement incomplet ({len(standings)} équipes) — ligue ignorée ce cycle.")
            return None

        m_dom_l, m_ext_l, n_matchs = _moyennes_venue_standings(standings)
        if saison_utilisee == season:
            prev = await _fetch_standings(season - 1)
            if prev:
                p_dom, p_ext, _ = _moyennes_venue_standings(prev)
                m_dom_l = fmc.moyenne_avec_prior(m_dom_l, n_matchs, p_dom)
                m_ext_l = fmc.moyenne_avec_prior(m_ext_l, n_matchs, p_ext)
        if not m_dom_l or not m_ext_l:
            return None

        pts_c1 = standings[min(ligue_cfg['c1']-1, len(standings)-1)]['points']
        pts_rel = standings[min(ligue_cfg['rel']-1, len(standings)-1)]['points']
        pts_euro = standings[min(ligue_cfg['euro']-1, len(standings)-1)]['points'] if ligue_cfg.get('euro') else None

        league_avg_gf = (m_dom_l + m_ext_l) / 2
        league_avg_ga = sum(t['all']['goals']['against'] for t in standings) / (sum(t['all']['played'] for t in standings) or 1)

        sos, sos_attack, mot, luck = {}, {}, {}, {}
        for team in standings:
            t_id = team['team']['id']
            j = team['all']['played'] or 1
            enjeux = [pts_c1, pts_rel] + ([pts_euro] if pts_euro is not None else [])
            d = min(abs(team['points'] - p_enjeu) for p_enjeu in enjeux)
            mot[t_id] = 1.0 + (0.10 * (1/(d+1))) if d <= 4 else (0.95 if d > 12 else 1.0)
            sos[t_id] = team['all']['goals']['against'] / j
            sos_attack[t_id] = team['all']['goals']['for'] / j
            luck[t_id] = fmc.facteur_luck(
                team['all']['goals']['for'] / j, team['all']['goals']['against'] / j,
                league_avg_gf, league_avg_ga,
            )

        resultat = (sos, sos_attack, mot, luck, m_dom_l, m_ext_l)
        cache_standings[cle] = {
            'data': resultat,
            'expire': datetime.now(timezone.utc) + timedelta(hours=12),
        }
        return resultat
    except Exception as e:
        log_info(f"⚠️ {ligue_cfg['nom']} : exception dans actualiser_stats_ligue — {e}")
        return None

def generer_matrice_dixon(l_dom, l_ext, ligue_id=None, saison=None):
    """
    Génère la matrice Dixon-Coles.
    Priorité : ρ estimé dynamiquement (MLE saison courante) > ρ statique par ligue > défaut.
    Taille dynamique : couvre 99.8% de la masse Poisson (min 10, max 15) pour éviter
    la troncature sur les ligues à fort volume de buts (Bundesliga, Eredivisie, λ ≥ 3.5).
    """
    rho_fb = get_rho_fallback(ligue_id) if ligue_id else RHO_DEFAULT
    rho = fmc.choisir_rho(RHO_DYNAMIQUE.get((ligue_id, saison)), rho_fb)
    max_goals = max(10, min(int(np.ceil(poisson.ppf(0.998, max(l_dom, l_ext)))) + 1, 15))
    p_d = [poisson.pmf(i, l_dom) for i in range(max_goals)]
    p_e = [poisson.pmf(i, l_ext) for i in range(max_goals)]
    m = np.outer(p_d, p_e).astype(float)
    m[0, 0] *= max(0, 1 - (l_dom * l_ext * rho))
    m[1, 0] *= max(0, 1 + (l_ext * rho))
    m[0, 1] *= max(0, 1 + (l_dom * rho))
    m[1, 1] *= max(0, 1 - rho)
    return m / np.sum(m)

_EPS_AH = 1e-6  # tolérance float pour quarts de handicap

def calculer_ev_ah(matrice, h, is_h, cote):
    esperance = 0.0
    n = matrice.shape[0]
    for i in range(n):
        for j in range(n):
            prob = matrice[i, j]
            if prob < 0.0001: continue
            score_diff = (i - j) if is_h else (j - i)
            res_net = score_diff + h

            if res_net > 0.25 + _EPS_AH:            payout = cote
            elif abs(res_net - 0.25) < _EPS_AH:     payout = 1.0 + (cote - 1.0) / 2
            elif abs(res_net) < _EPS_AH:             payout = 1.0
            elif abs(res_net + 0.25) < _EPS_AH:     payout = 0.5
            else:                                    payout = 0.0
            esperance += prob * payout
    return esperance - 1.0

def calculer_ev_total_asiatique(matrice, ligne, is_over, cote):
    """Calcule l'EV pour les Totaux Asiatiques (0.0, 0.25, 0.5, 0.75)."""
    esperance = 0.0
    n = matrice.shape[0]
    for i in range(n):
        for j in range(n):
            prob = matrice[i, j]
            if prob < 0.0001: continue

            total_match = i + j
            res_net = (total_match - ligne) if is_over else (ligne - total_match)

            if res_net > 0.25 + _EPS_AH:            payout = cote
            elif abs(res_net - 0.25) < _EPS_AH:     payout = 1.0 + (cote - 1.0) / 2
            elif abs(res_net) < _EPS_AH:             payout = 1.0
            elif abs(res_net + 0.25) < _EPS_AH:     payout = 0.5
            else:                                    payout = 0.0

            esperance += prob * payout
    return esperance - 1.0

def _calculer_cote_fair(ev_fn, cote_max=500.0):
    """
    Résout EV(cote)=0 par bisection.
    EV croît avec la cote : on cherche lo (EV<=0) et hi (EV>=0).
    """
    def ev_at(c):
        return ev_fn(max(c, 1.001))

    lo = 1.01
    if ev_at(lo) >= 0:
        return lo

    hi = 2.0
    while ev_at(hi) < 0:
        hi = min(hi * 1.5, cote_max)
        if hi >= cote_max and ev_at(hi) < 0:
            return cote_max

    for _ in range(80):
        mid = (lo + hi) / 2
        if ev_at(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calculer_cote_fair_ah(matrice, h, is_h):
    """Cote décimale fair (EV=0) pour un pari handicap asiatique."""
    return _calculer_cote_fair(lambda c: calculer_ev_ah(matrice, h, is_h, c))


def calculer_cote_fair_total(matrice, ligne, is_over):
    """Cote décimale fair (EV=0) pour un total asiatique."""
    return _calculer_cote_fair(lambda c: calculer_ev_total_asiatique(matrice, ligne, is_over, c))


def calculer_prob_modele_pari(matrice, market_key, h, is_h_odds=None, is_over=None):
    """
    Probabilité implicite du modèle pour le pari (1 / cote_fair).
    Aligné sur le NHL bot (Vraie_Cote_Bot → p_model = 1/cote_fair).
    """
    if market_key == 'spreads':
        c_fair = calculer_cote_fair_ah(matrice, h, is_h_odds)
    else:
        c_fair = calculer_cote_fair_total(matrice, h, is_over)
    return min(max(1.0 / c_fair, 0.001), 0.999)

def calculer_kelly_ah(matrice, h, is_h, cote):
    """
    Kelly exact pour Asian Handicap via l'approximation mean-variance.
    Utilise les 5 issues réelles (gagné, demi-gagné, push, demi-perdu, perdu)
    au lieu de la formule binaire p=(EV+1)/cote qui sous-estime la taille.
    f* = E[X] / E[X²]
    """
    e_x, e_x2 = 0.0, 0.0
    n = matrice.shape[0]
    for i in range(n):
        for j in range(n):
            prob = matrice[i, j]
            if prob < 0.0001: continue
            score_diff = (i - j) if is_h else (j - i)
            res_net = score_diff + h
            if res_net > 0.25 + _EPS_AH:        x = cote - 1.0
            elif abs(res_net - 0.25) < _EPS_AH: x = (cote - 1.0) / 2.0
            elif abs(res_net) < _EPS_AH:         x = 0.0
            elif abs(res_net + 0.25) < _EPS_AH: x = -0.5
            else:                                x = -1.0
            e_x  += prob * x
            e_x2 += prob * x * x
    return e_x / e_x2 if e_x2 > 1e-9 else 0.0

def calculer_kelly_total(matrice, ligne, is_over, cote):
    """
    Kelly exact pour Total Asiatique via l'approximation mean-variance.
    f* = E[X] / E[X²]
    """
    e_x, e_x2 = 0.0, 0.0
    n = matrice.shape[0]
    for i in range(n):
        for j in range(n):
            prob = matrice[i, j]
            if prob < 0.0001: continue
            total_match = i + j
            res_net = (total_match - ligne) if is_over else (ligne - total_match)
            if res_net > 0.25 + _EPS_AH:        x = cote - 1.0
            elif abs(res_net - 0.25) < _EPS_AH: x = (cote - 1.0) / 2.0
            elif abs(res_net) < _EPS_AH:         x = 0.0
            elif abs(res_net + 0.25) < _EPS_AH: x = -0.5
            else:                                x = -1.0
            e_x  += prob * x
            e_x2 += prob * x * x
    return e_x / e_x2 if e_x2 > 1e-9 else 0.0

# ==========================================
# 🔄 6. BOUCLE PRINCIPALE
# ==========================================

_dernier_purge_xi: datetime | None = None


def nettoyer_caches_memoire():
    """Vide la RAM en supprimant les vieilles données."""
    maintenant = datetime.now(timezone.utc)

    cles_matchs_a_supprimer = [k for k, v in cache_heures_matchs.items() if v < maintenant - timedelta(days=2)]
    for k in cles_matchs_a_supprimer:
        del cache_heures_matchs[k]

    # Expire est maintenant toujours UTC-aware (cohérent avec maintenant)
    cles_standings_a_supprimer = [k for k, v in cache_standings.items() if v['expire'] < maintenant]
    for k in cles_standings_a_supprimer:
        del cache_standings[k]

    # Purge RHO_DYNAMIQUE / DC_PARAMS : garder saison courante + N-1 uniquement
    annee = maintenant.year
    saison_courante = annee if maintenant.month >= 7 else annee - 1
    min_saison = saison_courante - 1
    cles_rho = [k for k in RHO_DYNAMIQUE if k[1] < min_saison]
    cles_dc  = [k for k in DC_PARAMS if k[1] < min_saison]
    for k in cles_rho:
        del RHO_DYNAMIQUE[k]
    for k in cles_dc:
        del DC_PARAMS[k]

    for id_m in [k for k in _CACHE_MODELE if k not in cache_heures_matchs]:
        del _CACHE_MODELE[id_m]
    global _dernier_purge_xi
    if _dernier_purge_xi is None or (maintenant - _dernier_purge_xi).total_seconds() > FOOT_MODEL_TTL_H * 3600:
        _cache_xi_type.clear()
        _cache_injuries_ids.clear()
        _cache_calendrier_equipe.clear()
        _dernier_purge_xi = maintenant
    n_fetch = _purger_cache_fetch()
    _purger_snapshots_memoire()

    log_info(f"🧹 Nettoyage RAM : {n_fetch} réponses API, {len(cles_matchs_a_supprimer)} matchs, "
             f"{len(cles_standings_a_supprimer)} ligues, "
             f"{len(cles_rho)} ρ et {len(cles_dc)} DC params purgés.")

_SPORTS_ACTIFS: dict = {"ts": 0.0, "keys": None}
_SPORTS_ACTIFS_TTL_S = 3600.0


async def ligue_active_odds_api(session, sport_key: str) -> bool:
    """Ligue en saison selon /v4/sports (endpoint gratuit, rafraîchi toutes les heures).
    En cas d'échec de l'appel, on considère la ligue active (pas de faux négatif)."""
    now = time.monotonic()
    if _SPORTS_ACTIFS["keys"] is None or now - _SPORTS_ACTIFS["ts"] > _SPORTS_ACTIFS_TTL_S:
        data = await fetch_async(session, f"https://api.the-odds-api.com/v4/sports/?apiKey={API_ODDS_KEY}")
        if isinstance(data, list) and data:
            _SPORTS_ACTIFS["keys"] = {d.get("key") for d in data if d.get("active")}
            _SPORTS_ACTIFS["ts"] = now
        elif _SPORTS_ACTIFS["keys"] is None:
            return True
    return sport_key in _SPORTS_ACTIFS["keys"]


async def traiter_une_ligue(session, ligue) -> int:
    """Traite une ligue : récupère stats, cotes et matchs, lance les analyses.
    Retourne le nombre de matchs trouvés dans la fenêtre 7 jours."""
    if not await ligue_active_odds_api(session, ligue['key']):
        logging.info(f"[INACTIVE] {ligue['nom']} : hors saison côté Odds API — ignorée")
        return 0
    saison_correcte = obtenir_saison_api(ligue['nom'])
    log_info(f"⌛ Analyse : {ligue['nom']} (Saison API: {saison_correcte})...")

    stats = await actualiser_stats_ligue(session, ligue, saison_correcte)
    if not stats:
        return 0

    # Snapshots : toujours spreads + totals (historique complet même si un marché est coupé)
    url_cotes = (
        f"https://api.the-odds-api.com/v4/sports/{ligue['key']}/odds/"
        f"?apiKey={API_ODDS_KEY}&regions=eu&markets=spreads,totals"
        f"&includeBetLimits=true"
    )
    cotes = await fetch_async(session, url_cotes)
    n_snap = await enregistrer_snapshots_ligue(ligue, cotes)
    if n_snap:
        logging.info(f"[SNAP] {ligue['nom']} : {n_snap} changement(s) de cote")

    jours = 7 if FOOT_SCAN_HEURES_MAX <= 0 else max(1, min(10, int(np.ceil(FOOT_SCAN_HEURES_MAX / 24.0)) + 1))
    date_deb = datetime.now().strftime('%Y-%m-%d')
    date_fin = (datetime.now() + timedelta(days=jours)).strftime('%Y-%m-%d')
    matchs = await fetch_cached(
        session,
        f"{URL_FOOTBALL}/fixtures?league={ligue['id']}&season={saison_correcte}&from={date_deb}&to={date_fin}&timezone=Europe/Paris",
        HEADERS_FB, FOOT_FIXTURES_TTL_MIN * 60.0,
    )

    a_venir = [
        m for m in (matchs.get('response', []) if matchs else [])
        if (m.get('fixture') or {}).get('status', {}).get('short') in ("NS", "TBD")
    ]
    n_matchs = len(a_venir)

    if isinstance(cotes, list) and a_venir:
        MATCH_BATCH = 5
        all_matchs = a_venir
        for i in range(0, len(all_matchs), MATCH_BATCH):
            chunk = all_matchs[i:i + MATCH_BATCH]
            chunk_tasks = [analyser_un_match(session, m, ligue, saison_correcte, *stats, cotes) for m in chunk]
            results = await asyncio.gather(*chunk_tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    log_info(f"⚠️ Match ignoré suite à une erreur de donnée : {res}")
            if i + MATCH_BATCH < len(all_matchs):
                await asyncio.sleep(0.5)
        _maj_clv_skips_foot(ligue, cotes)

    return n_matchs


def _maj_clv_skips_foot(ligue, cotes):
    """Met à jour la close des écartés avec les cotes déjà téléchargées (0 requête extra)."""
    if not skips_actif("FOOT") or not isinstance(cotes, list):
        return

    def _close(row):
        if (row.get("Ligue") or "") != (ligue.get("nom") or ""):
            return None
        home, away = row.get("Domicile") or "", row.get("Exterieur") or ""
        match_o = next(
            (
                c for c in cotes
                if (process.extractOne(home, [c.get("home_team") or ""])[1]
                    + process.extractOne(away, [c.get("away_team") or ""])[1]) / 2 > 85
            ),
            None,
        )
        if not match_o:
            return None
        pin = next((b for b in match_o.get("bookmakers") or [] if b.get("key") == "pinnacle"), None)
        if not pin:
            return None
        marche = row.get("Marche") or ""
        sel = row.get("Selection") or ""
        try:
            h = float(row.get("Handicap"))
        except (TypeError, ValueError):
            return None
        for mkt in pin.get("markets") or []:
            if mkt.get("key") != marche:
                continue
            for out in mkt.get("outcomes") or []:
                if str(out.get("name")) != str(sel):
                    continue
                try:
                    if abs(float(out.get("point", 0)) - h) > 0.01:
                        continue
                    return float(out.get("price"))
                except (TypeError, ValueError):
                    continue
        return None

    skips_actualiser_clv(FICHIER_SKIPS_FOOT, _close)


def _ligne_clv_exacte(h_pari: float, h_api: float) -> bool:
    """Même ligne que le pari (quarts asiatiques, arrondi 2 décimales)."""
    a, b = round(float(h_pari), 2), round(float(h_api), 2)
    if abs(a) < 0.01 and abs(b) < 0.01:
        return True
    return a == b


def _equipe_clv_match(equipe: str, nom_api: str, eq_dom: str = "", eq_ext: str = "") -> bool:
    """
    Même côté que le pari — ne pas confondre dom/ext (ex. Molde -0.25 ≠ Aalesund -0.25).
    Les alias dom/ext ne servent que si equipe correspond déjà à ce côté (Mjällby / Mjallby).
    """
    nom_n = _normaliser_equipe_clv(nom_api)
    eq_n = _normaliser_equipe_clv(equipe)
    if nom_n == eq_n:
        return True
    if process.extractOne(eq_n, [nom_n])[1] >= 90:
        return True
    for ref_raw in (eq_dom, eq_ext):
        if not ref_raw:
            continue
        ref = _normaliser_equipe_clv(ref_raw)
        if process.extractOne(eq_n, [ref])[1] < FOOT_CLV_SCORE_MIN_RELAX:
            continue
        if process.extractOne(nom_n, [ref])[1] >= FOOT_CLV_SCORE_MIN_RELAX:
            return True
    return False


def _formater_pari_clv(equipe: str, handicap: float, market_key: str) -> str:
    """Libellé Telegram CLV — totaux sans signe +, AH avec (+/-)."""
    h = float(handicap)
    sel = str(equipe)
    if market_key == 'totals' or sel.lower() in ('over', 'under'):
        return f"{sel} {h:g}"
    return f"{sel} ({h:+g})"


def _lignes_pin_disponibles(market, equipe: str, market_key: str,
                            eq_dom: str = "", eq_ext: str = "") -> list[float]:
    """Lignes Pinnacle proposées pour le même côté (diagnostic CLV)."""
    if market_key == 'totals':
        return sorted({
            round(float(o.get('point', 0)), 2)
            for o in market.get('outcomes', [])
            if o['name'].lower() == str(equipe).lower()
        })
    return sorted({
        round(float(o.get('point', 0)), 2)
        for o in market.get('outcomes', [])
        if o['name'].lower() not in ('over', 'under')
        and _equipe_clv_match(equipe, o['name'], eq_dom, eq_ext)
    })


def _outcome_clv_fallback(market, equipe, handicap, market_key, eq_dom="", eq_ext=""):
    """
    Repli : même côté, ligne la plus proche (foot AH = 1 ligne principale sur l'API).
    Les totaux gardent toutes les lignes quand elles sont exposées.
    """
    tol = FOOT_CLV_LIGNE_TOL
    h_pari = float(handicap)
    candidats = []
    for o in market.get('outcomes', []):
        if market_key == 'totals':
            if o['name'].lower() != str(equipe).lower():
                continue
        else:
            if o['name'].lower() in ('over', 'under'):
                continue
            if not _equipe_clv_match(equipe, o['name'], eq_dom, eq_ext):
                continue
        h_api = float(o.get('point', 0))
        if _ligne_clv_exacte(h_pari, h_api):
            continue
        dist = abs(h_api - h_pari)
        if dist <= tol:
            candidats.append((dist, o))
    if not candidats:
        return None
    _, best = min(candidats, key=lambda x: x[0])
    h_ref = float(best.get('point', 0))
    log_info(
        f"[CLV] Ligne repli {market_key} : {equipe} {h_pari:g} -> Pinnacle {h_ref:g} "
        f"({eq_dom} vs {eq_ext})"
    )
    return best


def _normaliser_equipe_clv(nom: str) -> str:
    """NAME_MAPPING + sans accents pour fuzzy CLV (Örgryte / Orgryte, Kalmar FF / Kalmar)."""
    if not nom:
        return nom
    mapped = NAME_MAPPING.get(nom, nom)
    nf = unicodedata.normalize('NFKD', mapped)
    return ''.join(c for c in nf if not unicodedata.combining(c))


def _score_event_clv(eq_dom: str, eq_ext: str, home_api: str, away_api: str) -> float:
    dom_s = process.extractOne(_normaliser_equipe_clv(eq_dom), [_normaliser_equipe_clv(home_api)])[1]
    ext_s = process.extractOne(_normaliser_equipe_clv(eq_ext), [_normaliser_equipe_clv(away_api)])[1]
    return (dom_s + ext_s) / 2


def _trouver_event_clv(data, eq_dom: str, eq_ext: str):
    """Meilleur event Pinnacle — ordre normal ou inversé, seuil relaxé en secours."""
    if not data:
        return None, "api_vide"
    best_event, best_score = None, 0.0
    for e in data:
        s_normal = _score_event_clv(eq_dom, eq_ext, e['home_team'], e['away_team'])
        s_swap = _score_event_clv(eq_dom, eq_ext, e['away_team'], e['home_team'])
        s = max(s_normal, s_swap)
        if s > best_score:
            best_score, best_event = s, e
    if best_event and best_score >= FOOT_CLV_SCORE_MIN:
        return best_event, None
    if best_event and best_score >= FOOT_CLV_SCORE_MIN_RELAX:
        log_info(
            f"[CLV] Match scores relaxé ({best_score:.0f}) : "
            f"{eq_dom} vs {eq_ext} → {best_event['home_team']} vs {best_event['away_team']}"
        )
        return best_event, None
    return None, f"event_introuvable (best={best_score:.0f})"


def _marche_clv_coherent(market, equipe: str, market_key: str,
                         eq_dom: str = "", eq_ext: str = "") -> bool:
    """True si le marché contient au moins une ligne du bon côté (totals vs spreads)."""
    if not market or not market.get('outcomes'):
        return False
    sel = str(equipe).lower()
    for o in market['outcomes']:
        nom = str(o.get('name', '')).lower()
        if market_key == 'totals':
            if nom == sel:
                return True
        elif nom not in ('over', 'under') and _equipe_clv_match(equipe, o['name'], eq_dom, eq_ext):
            return True
    return False


def _marche_clv_depuis_pinnacle(pinnacle: dict | None, market_key: str) -> dict | None:
    """Marché Pinnacle fusionné (bulk ou event) — ligne principale + alternate_*."""
    if not pinnacle:
        return None
    market = _fusionner_marches_pinnacle(pinnacle, market_key)
    if not market:
        market = next((mkt for mkt in pinnacle['markets'] if mkt['key'] == market_key), None)
    return market


def _marche_clv_alternatif(market_key: str) -> str:
    return 'alternate_totals' if market_key == 'totals' else 'alternate_spreads'


def _fusionner_marches_pinnacle(pinnacle: dict, market_key: str) -> dict | None:
    """Fusionne ligne principale + alternate_* (toutes les lignes Pinnacle foot)."""
    alt_key = _marche_clv_alternatif(market_key)
    cles = {market_key, alt_key}
    fusion: dict[tuple, dict] = {}
    for mkt in pinnacle.get('markets', []):
        if mkt.get('key') not in cles:
            continue
        for o in mkt.get('outcomes', []):
            nom = str(o.get('name', ''))
            pt = round(float(o.get('point', 0)), 2)
            fusion[(nom.lower(), pt)] = o
    if not fusion:
        return None
    return {'key': market_key, 'outcomes': list(fusion.values())}


async def _fetch_marche_clv_event(session, sport_key: str, event_id: str, market_key: str):
    """Cotes Pinnacle par event — totals/spreads + lignes alternatives."""
    alt_key = _marche_clv_alternatif(market_key)
    url = (
        f"https://api.the-odds-api.com/v4/sports/{sport_key}/events/{event_id}/odds/"
        f"?apiKey={API_ODDS_KEY}&regions=eu&bookmakers=pinnacle"
        f"&markets={market_key},{alt_key}&oddsFormat=decimal"
    )
    data = await fetch_async(session, url, {})
    if not data or not isinstance(data, dict):
        log_info(
            f"[CLV] event odds vide ({sport_key} / {event_id[:8]}… / {market_key})"
        )
        return None
    pinnacle = next((b for b in data.get('bookmakers', []) if b['key'] == 'pinnacle'), None)
    if not pinnacle:
        log_info(
            f"[CLV] Pinnacle absent event odds ({sport_key} / {event_id[:8]}… / {market_key})"
        )
        return None
    market = _fusionner_marches_pinnacle(pinnacle, market_key)
    if not market:
        log_info(
            f"[CLV] marché {market_key} vide event odds ({sport_key} / {event_id[:8]}…)"
        )
    return market


async def _resoudre_pari_clv_async(session, sport_key, data, eq_dom, eq_ext, equipe, handicap,
                                   market_key, cache_event_marche: dict):
    """
    Résout event + outcome Pinnacle pour un pari (lignes principales + alternate_*).
    Retourne (outcome, market, event, err) — err=None si OK.
    """
    event, err = _trouver_event_clv(data, eq_dom, eq_ext)
    if err:
        return None, None, None, err
    event_id = event.get('id')
    pinnacle = next((b for b in event.get('bookmakers', []) if b['key'] == 'pinnacle'), None)
    market = None
    if event_id:
        cache_key = (event_id, market_key)
        if cache_key not in cache_event_marche:
            cache_event_marche[cache_key] = await _fetch_marche_clv_event(
                session, sport_key, event_id, market_key,
            )
        market = cache_event_marche.get(cache_key)
    if not _marche_clv_coherent(market, equipe, market_key, eq_dom, eq_ext):
        bulk = _marche_clv_depuis_pinnacle(pinnacle, market_key)
        if bulk and _marche_clv_coherent(bulk, equipe, market_key, eq_dom, eq_ext):
            if market and market is not bulk:
                log_info(
                    f"[CLV] Repli bulk {market_key} ({eq_dom} vs {eq_ext}) — "
                    f"cache/event incohérent pour {equipe}"
                )
            market = bulk
        elif not _marche_clv_coherent(market, equipe, market_key, eq_dom, eq_ext):
            market = bulk
    if not market:
        return None, None, event, f"marche_{market_key}_absent"
    outcome = _trouver_outcome_clv(market, equipe, handicap, market_key, eq_dom, eq_ext)
    if not outcome:
        pari_txt = _formater_pari_clv(equipe, handicap, market_key)
        dispo = _lignes_pin_disponibles(market, equipe, market_key, eq_dom, eq_ext)
        dispo_txt = ", ".join(f"{x:+g}" if market_key == 'spreads' else f"{x:g}" for x in dispo)
        dispo_txt = dispo_txt or "aucune"
        return None, market, event, f"ligne_absente ({pari_txt}) pin=[{dispo_txt}]"
    return outcome, market, event, None


def _resoudre_pari_clv(data, eq_dom, eq_ext, equipe, handicap, market_key):
    """Sync — bulk odds uniquement (tests / pré-check signal). Préférer _resoudre_pari_clv_async."""
    event, err = _trouver_event_clv(data, eq_dom, eq_ext)
    if err:
        return None, None, None, err
    pinnacle = next((b for b in event.get('bookmakers', []) if b['key'] == 'pinnacle'), None)
    if not pinnacle:
        return None, None, event, "pinnacle_absent"
    market = _marche_clv_depuis_pinnacle(pinnacle, market_key)
    if not market:
        return None, None, event, f"marche_{market_key}_absent"
    outcome = _trouver_outcome_clv(market, equipe, handicap, market_key, eq_dom, eq_ext)
    if not outcome:
        pari_txt = _formater_pari_clv(equipe, handicap, market_key)
        dispo = _lignes_pin_disponibles(market, equipe, market_key, eq_dom, eq_ext)
        dispo_txt = ", ".join(f"{x:+g}" if market_key == 'spreads' else f"{x:g}" for x in dispo)
        dispo_txt = dispo_txt or "aucune"
        return None, market, event, f"ligne_absente ({pari_txt}) pin=[{dispo_txt}]"
    return outcome, market, event, None


def _trouver_outcome_clv(market, equipe, handicap, market_key, eq_dom="", eq_ext=""):
    """Ligne exacte du pari, sinon repli proche (même côté, tol FOOT_CLV_LIGNE_TOL)."""
    exacts = []
    for o in market.get('outcomes', []):
        if market_key == 'totals':
            if o['name'].lower() != str(equipe).lower():
                continue
        else:
            if o['name'].lower() in ('over', 'under'):
                continue
            if not _equipe_clv_match(equipe, o['name'], eq_dom, eq_ext):
                continue
        if _ligne_clv_exacte(handicap, float(o.get('point', 0))):
            exacts.append(o)
    if len(exacts) == 1:
        return exacts[0]
    if len(exacts) > 1:
        eq_n = _normaliser_equipe_clv(equipe)
        for o in exacts:
            if _normaliser_equipe_clv(o['name']) == eq_n:
                return o
        for o in exacts:
            if process.extractOne(eq_n, [_normaliser_equipe_clv(o['name'])])[1] >= 90:
                return o
    return _outcome_clv_fallback(market, equipe, handicap, market_key, eq_dom, eq_ext)


def _fenetre_alerte_clv(clv_notifie: int, mins_avant: float):
    """Retourne (envoyer, label, nouveau_clv_notifie) pour Telegram CLV."""
    if clv_notifie >= 2:
        return False, "", clv_notifie
    if clv_notifie == 0:
        if 50 <= mins_avant <= 80:
            return True, "⏱️ CLV ~1h avant KO", 1
        if 15 <= mins_avant < 50:
            return True, "⏱️ CLV pré-KO (rattrapage ~1h)", 1
        if 0 < mins_avant < 15:
            return True, "⏰ CLV avant coup d'envoi (rattrapage)", 1
    elif clv_notifie == 1:
        if 3 <= mins_avant <= 12:
            return True, "🔒 CLV ~5 min avant KO", 2
        if 0 <= mins_avant < 3:
            return True, "🔒 Closing line pré-KO (rattrapage)", 2
    return False, "", clv_notifie


def _cfg_ligue_depuis_tag(ligue_tag: str):
    ligue_nom = ligue_tag.split(' [')[0].strip()
    cfg = next((l for l in CHAMPIONNATS if l['nom'] == ligue_nom), None)
    if cfg:
        return cfg
    return next((l for l in CHAMPIONNATS if l['nom'].replace('🇸🇪 ', '').replace('🇫🇷 ', '') in ligue_nom
                 or ligue_nom.endswith(l['nom'].split()[-1])), None)


async def tracker_clv_async(session):
    """
    Tracker CLV dédié — tourne au début (et fin) de chaque cycle.

    Pour chaque pari PENDING :
      1. Re-fetch Pinnacle (groupé par ligue/marché)
      2. Met à jour cote_cloture + clv
      3. Telegram ~H-1h puis ~H-5min (clv_notifie 0→1→2)
      4. Si résolution impossible à H-90 : alerte d'échec (clv_fail_notifie) — plus de silence

    CLV = (cote_prise / cote_clôture) - 1 — event odds + alternate_totals/spreads Pinnacle.
    """
    async with db_lock:
        async with db_conn.execute(
            """SELECT id_match, equipe, handicap, cote_prise, ligue,
                      equipe_dom, equipe_ext, kickoff, clv_notifie, clv_fail_notifie
               FROM paris_log WHERE statut='PENDING'"""
        ) as cursor:
            pending = await cursor.fetchall()

    if not pending:
        return 0

    now = datetime.now(timezone.utc)
    par_ligue: dict = {}
    sans_meta = []

    for row in pending:
        (id_m, equipe, handicap, cote_prise, ligue_tag, eq_dom, eq_ext,
         kickoff, clv_notifie, clv_fail_notifie) = row

        mins_avant = None
        if kickoff:
            try:
                ko_dt = datetime.fromisoformat(kickoff.replace('Z', '+00:00'))
                mins_avant = (ko_dt - now).total_seconds() / 60
                if now > ko_dt + timedelta(minutes=10):
                    continue
            except Exception:
                pass

        if mins_avant is not None and mins_avant > FOOT_CLV_TRACK_HEURES * 60:
            continue

        if not eq_dom or not eq_ext:
            sans_meta.append((id_m, equipe, handicap, ligue_tag, mins_avant, clv_fail_notifie))
            continue

        market_key = 'spreads' if '[spreads]' in ligue_tag else 'totals'
        ligue_cfg = _cfg_ligue_depuis_tag(ligue_tag)
        if not ligue_cfg:
            log_info(f"[CLV] Ligue inconnue dans tag : {ligue_tag}")
            continue

        cle = (ligue_cfg['key'], market_key)
        if cle not in par_ligue:
            par_ligue[cle] = {'cfg': ligue_cfg, 'market_key': market_key, 'bets': []}
        par_ligue[cle]['bets'].append({
            'id_m': id_m, 'equipe': equipe, 'handicap': handicap, 'cote_prise': cote_prise,
            'eq_dom': eq_dom, 'eq_ext': eq_ext, 'kickoff': kickoff,
            'clv_notifie': clv_notifie or 0, 'clv_fail_notifie': clv_fail_notifie or 0,
            'mins_avant': mins_avant, 'ligue_cfg': ligue_cfg, 'market_key': market_key,
        })

    mises_a_jour = 0

    for pari in sans_meta:
        id_m, equipe, handicap, ligue_tag, mins_avant, clv_fail_notifie = pari
        if (FOOT_CLV_ALERT_ECHEC and not clv_fail_notifie
                and mins_avant is not None and 0 < mins_avant <= 90):
            await envoyer_telegram_async(session,
                f"⚠️ *CLV bloqué — métadonnées manquantes*\n"
                f"🏷 {ligue_tag}\n"
                f"💎 {_formater_pari_clv(equipe, handicap, 'totals' if '[totals]' in ligue_tag else 'spreads')}\n"
                f"_Impossible de tracker (equipe_dom/ext absent en base). "
                f"Paris ancien ou bug à l'enregistrement._"
            )
            async with db_lock:
                await db_conn.execute(
                    "UPDATE paris_log SET clv_fail_notifie=1 "
                    "WHERE id_match=? AND equipe=? AND handicap=?",
                    (id_m, equipe, handicap),
                )
                await db_conn.commit()

    cache_event_marche: dict = {}

    for (sport_key, market_key), info in par_ligue.items():
        ligue_cfg = info['cfg']
        url_odds = (f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
                    f"?apiKey={API_ODDS_KEY}&regions=eu&bookmakers=pinnacle"
                    f"&markets={market_key}&oddsFormat=decimal")
        data = await fetch_async(session, url_odds, {})
        if not data or not isinstance(data, list):
            for bet in info['bets']:
                await _alerter_echec_clv(
                    session, bet, f"api_odds_vide ({sport_key})", reset_fail=False,
                )
            continue

        for bet in info['bets']:
            id_m = bet['id_m']
            equipe, handicap, cote_prise = bet['equipe'], bet['handicap'], bet['cote_prise']
            eq_dom, eq_ext = bet['eq_dom'], bet['eq_ext']
            clv_notifie = bet['clv_notifie']
            clv_fail_notifie = bet['clv_fail_notifie']
            mins_avant = bet['mins_avant']
            mk = bet['market_key']

            outcome, _market, _event, err = await _resoudre_pari_clv_async(
                session, sport_key, data, eq_dom, eq_ext, equipe, handicap, mk, cache_event_marche,
            )
            if err:
                pari_txt = _formater_pari_clv(equipe, handicap, mk)
                log_info(f"[CLV] {err} — {eq_dom} vs {eq_ext} ({pari_txt})")
                await _alerter_echec_clv(session, bet, err)
                continue

            cote_actuelle = float(outcome['price'])
            clv_val = round((cote_prise / cote_actuelle) - 1, 4)
            h_pin = float(outcome.get('point', handicap))
            ligne_exacte = _ligne_clv_exacte(handicap, h_pin)
            cote_close_nv, p_nv_close, clv_nv = _clv_novig_cloture(
                _market, outcome, mk, cote_prise, ligne_exacte,
            )

            envoyer_alerte, label_alerte, new_notifie = False, "", clv_notifie
            if mins_avant is not None:
                envoyer_alerte, label_alerte, new_notifie = _fenetre_alerte_clv(
                    clv_notifie, mins_avant,
                )

            async with db_lock:
                await db_conn.execute(
                    """UPDATE paris_log SET cote_cloture=?, clv=?, clv_notifie=?,
                       clv_fail_notifie=0, ligne_cloture=?, ligne_changee=?,
                       p_novig_cloture=?, clv_novig=?
                       WHERE id_match=? AND equipe=? AND handicap=?""",
                    (cote_actuelle, clv_val, new_notifie, h_pin, int(not ligne_exacte),
                     p_nv_close, clv_nv, id_m, equipe, handicap),
                )
                await db_conn.commit()
            mises_a_jour += 1

            if envoyer_alerte:
                clv_emoji = "🟢" if clv_val > 0 else "🔴"
                pct = f"{clv_val:+.1%}"
                pari_txt = _formater_pari_clv(equipe, handicap, mk)
                if ligne_exacte:
                    cote_ligne = f"📉 Cote actuelle Pinnacle : *{cote_actuelle:.2f}*"
                else:
                    ref_txt = _formater_pari_clv(equipe, h_pin, mk)
                    cote_ligne = (
                        f"📐 Réf. Pinnacle : *{ref_txt}* @ {cote_actuelle:.2f}\n"
                        f"_(ligne retirée de l'API — CLV indicatif)_"
                    )
                await envoyer_telegram_async(session,
                    f"📊 *CLV — {ligue_cfg['nom']}*\n"
                    f"⚽ {eq_dom} vs {eq_ext}\n"
                    f"💎 *{pari_txt}* pris @ {cote_prise:.2f}\n"
                    f"{cote_ligne}\n"
                    f"{clv_emoji} CLV : *{pct}*\n"
                    f"_{label_alerte}_"
                )

    if mises_a_jour:
        log_info(f"[CLV] {mises_a_jour} paris mis à jour.")
    return mises_a_jour


def _clv_novig_cloture(market, outcome, market_key: str, cote_prise: float, ligne_exacte: bool):
    """
    (cote clôture no-vig, p no-vig, CLV no-vig). CLV no-vig = cote_prise × p_novig − 1
    (EV du pari au prix juste de clôture). None si ligne différente : on ne compare pas −0.5 à −0.75.
    """
    if not ligne_exacte or not market:
        return None, None, None
    try:
        nom = str(outcome['name'])
        h = float(outcome.get('point', 0))
        prix = float(outcome['price'])
    except (KeyError, TypeError, ValueError):
        return None, None, None
    partner = None
    for o in market.get('outcomes', []):
        if str(o.get('name')) == nom:
            continue
        try:
            hp = float(o.get('point', 0))
        except (TypeError, ValueError):
            continue
        cible = h if market_key == 'totals' else -h
        if abs(hp - cible) < 0.01:
            partner = float(o['price'])
            break
    if not partner:
        return None, None, None
    c_nv = cote_fair_2way(prix, partner)
    if not c_nv or c_nv <= 1.0:
        return None, None, None
    p_nv = 1.0 / c_nv
    return round(c_nv, 4), round(p_nv, 4), round(cote_prise * p_nv - 1.0, 4)


async def _alerter_echec_clv(session, bet: dict, reason: str, reset_fail: bool = True):
    """Telegram unique si le CLV ne peut pas être calculé avant le KO (fin du silence)."""
    if not FOOT_CLV_ALERT_ECHEC:
        return
    mins_avant = bet.get('mins_avant')
    if mins_avant is None or mins_avant > 90 or mins_avant <= 0:
        return
    if bet.get('clv_fail_notifie'):
        return
    ligue_cfg = bet['ligue_cfg']
    eq_dom, eq_ext = bet['eq_dom'], bet['eq_ext']
    equipe, handicap = bet['equipe'], bet['handicap']
    mk = bet.get('market_key', 'spreads')
    pari_txt = _formater_pari_clv(equipe, handicap, mk)
    await envoyer_telegram_async(session,
        f"⚠️ *CLV bloqué — {ligue_cfg['nom']}*\n"
        f"⚽ {eq_dom} vs {eq_ext}\n"
        f"💎 {pari_txt}\n"
        f"❌ *Raison :* `{reason}`\n"
        f"⏳ *{mins_avant:.0f} min* avant KO — le bot réessaie chaque cycle.\n"
        f"_Si le match approche sans alerte CLV normale, vérifier les logs `[CLV]`._"
    )
    if reset_fail:
        async with db_lock:
            await db_conn.execute(
                "UPDATE paris_log SET clv_fail_notifie=1 "
                "WHERE id_match=? AND equipe=? AND handicap=?",
                (bet['id_m'], equipe, handicap),
            )
            await db_conn.commit()


async def lancer_scan_global_async() -> int:
    """Retourne le nombre de matchs détectés dans la fenêtre 0-24h."""
    log_info(f"--- DÉBUT CYCLE ({datetime.now().strftime('%H:%M')}) ---")
    nettoyer_caches_memoire()

    matchs_detectes = 0
    async with aiohttp.ClientSession() as session:
        await actualiser_kelly_adaptatif()        # 📐 Kelly dynamique selon drawdown
        await verifier_resultats_matchs(session)
        await _regler_skips_foot(session)
        await tracker_clv_async(session)          # CLV proactif avant le scan des ligues
        await verifier_xi_audit_async(session)    # XI probable vs officiel avant KO

        # Traitement par lots de 4 ligues en parallèle (réduit le dead-wait de 160s à ~40s)
        BATCH_SIZE = 4
        for i in range(0, len(CHAMPIONNATS), BATCH_SIZE):
            batch = CHAMPIONNATS[i:i+BATCH_SIZE]
            resultats = await asyncio.gather(*[traiter_une_ligue(session, l) for l in batch])
            matchs_detectes += sum(r or 0 for r in resultats)
            await asyncio.sleep(1)

        n_skips = flush_skips_foot()
        if n_skips:
            logging.info(f"[SKIPS] {n_skips} ligne(s) journal mises à jour")
        await exporter_historique_csv()
        publier_skips(FICHIER_SKIPS_FOOT)
        try:
            await exporter_snapshots_csv()
        except Exception as e:
            log_info(f"⚠️ Export snapshots échoué : {e}")

        if FOOT_CLV_DOUBLE_PASS:
            n_clv = await tracker_clv_async(session)
            if n_clv:
                log_info(f"[CLV] 2e passe fin de cycle ({n_clv} paris).")

        n_xi = await verifier_xi_audit_async(session)
        if n_xi:
            log_info(f"[XI audit] {n_xi} match(s) notifié(s) fin de cycle.")

        await alerter_clv_moyenne_degradee(session)

    return matchs_detectes


def calculer_pause(duree_cycle_s: float) -> int:
    """Cadence fixe FOOT_SCAN_INTERVAL_SEC entre deux débuts de cycle (min 30 s de pause)."""
    return int(max(30.0, FOOT_SCAN_INTERVAL_SEC - duree_cycle_s))


async def main_loop():
    global semaphore, db_lock
    semaphore = asyncio.Semaphore(5)
    db_lock = asyncio.Lock()

    await init_db()
    store = _recharger_calib_ah()
    if FOOT_CALIB_AH:
        n_l = len(store.get("ligues") or {})
        log_info(f"📐 Calibration AH live : {n_l} ligue(s) ({FOOT_CALIB_AH_FILE})")

    log_info("🚀 Démarrage du Superviseur Sniper Football V25 Gold (aiosqlite)...")
    log_info(
        f"⏱️ Fenêtre prise de paris : "
        f"{'ouverture Pinnacle' if FOOT_SCAN_HEURES_MAX <= 0 else f'H-{FOOT_SCAN_HEURES_MAX:.0f}'}"
        f" → H-{FOOT_SCAN_HEURES_MIN:g} | scan toutes les {FOOT_SCAN_INTERVAL_SEC}s "
        f"| cache modèle {FOOT_MODEL_TTL_H:g}h | snapshots {'on' if FOOT_SNAPSHOTS_ACTIF else 'off'}"
    )
    log_info(f"🧬 Version modèle : {VERSION_MODELE}")
    if FOOT_CLV_ALERT_MOYENNE:
        log_info(
            f"📡 Alerte CLV moyenne : seuil {FOOT_CLV_ALERT_SEUIL:+.0%} "
            f"sur {FOOT_CLV_ALERT_FENETRE} paris (cooldown {FOOT_CLV_ALERT_COOLDOWN_H:.0f}h)"
        )
    log_info(
        f"🎯 Marchés actifs : {', '.join(sorted(FOOT_MARCHES_ACTIFS)) or 'aucun'}"
    )
    if FOOT_AH_LIGUES_EXCLUES:
        log_info(
            f"🚫 AH ligues gelées (ids) : {sorted(FOOT_AH_LIGUES_EXCLUES)}"
        )
    if FOOT_TOTALS_LIGUES_EXCLUES:
        log_info(f"🚫 Totals ligues gelées (ids) : {sorted(FOOT_TOTALS_LIGUES_EXCLUES)}")
    if FOOT_P1_AH:
        tier_txt = "tier Top7/Mid6/Niche5" if FOOT_EV_MIN_AH_TIER else "EV min ligue"
        cap_txt = (
            f"cap {FOOT_AH_MAX_LIGUE_SAISON}/ligue/saison"
            if FOOT_AH_MAX_LIGUE_SAISON > 0 else "sans cap"
        )
        log_info(
            f"🎚️ P1 AH live : EV max {FOOT_EV_MAX_AH:.0%}, {tier_txt}, {cap_txt} "
            f"(parité backtest --p1-ah)"
        )
    if FOOT_P1_TOTALS:
        tier_t = "tier Top7/Mid6/Niche5" if FOOT_EV_MIN_TOTALS_TIER else "EV min ligue"
        log_info(
            f"🎚️ P1 totals live : EV max {FOOT_EV_MAX_TOTALS:.0%}, {tier_t} "
            f"(resserre volume automne)"
        )
    if FOOT_API_ALERT:
        log_info(
            f"🚨 Alerte API down : seuil {FOOT_API_ALERT_SEUIL} échecs "
            f"(cooldown {FOOT_API_ALERT_COOLDOWN_H:.0f}h) — Odds + API-Football"
        )
    if FOOT_FATIGUE_AH_ACTIF:
        cup_txt = (
            f"coupe UEFA ±{FOOT_FATIGUE_CUP_HEURES:.0f}h"
            if FOOT_FATIGUE_CUP_ACTIF else "sans filtre coupe"
        )
        repos_txt = (
            f"repos≥{FOOT_FATIGUE_MIN_REPOS_J:g}j"
            if FOOT_FATIGUE_MIN_REPOS_J > 0 else "repos off"
        )
        log_info(
            f"😴 Fatigue AH : ≤{FOOT_FATIGUE_MAX_MATCHS-1} matchs "
            f"/{FOOT_FATIGUE_FENETRE_J:.0f}j avant, {repos_txt}, {cup_txt} "
            f"(mode {FOOT_FATIGUE_AH_MODE})"
        )
    if FOOT_STEAM_ACTIF:
        log_info(
            f"📉 Steam (AH{' + totals' if FOOT_STEAM_TOTALS_ACTIF else ''}) : "
            f"ref {FOOT_STEAM_FENETRE_MIN} min (min {FOOT_STEAM_MIN_AGE_MIN}), "
            f"block ≥{FOOT_STEAM_BLOCK_PCT:.0%}, "
            f"warn ≥{FOOT_STEAM_WARN_PCT:.0%} (+{FOOT_STEAM_EV_EXTRA:.0%} EV) "
            f"— live only (pas de BT)"
        )
    if FOOT_AH_SHRINK_ACTIF:
        log_info(
            f"⚖️ Shrink AH : {FOOT_AH_SHRINK_W:.0%} modèle + "
            f"{1.0 - FOOT_AH_SHRINK_W:.0%} no-vig Pinnacle "
            f"| totals : {'shrink ' + format(fmc.FOOT_TOTALS_SHRINK_W, '.0%') if fmc.FOOT_TOTALS_SHRINK_ACTIF else 'sans shrink'}"
        )
    if FOOT_AH_MAX_DESACCORD > 0:
        log_info(
            f"🎯 Filtre désaccord AH : skip si |p_modèle−p_Pin| > "
            f"{FOOT_AH_MAX_DESACCORD:.0%} | totals {fmc.FOOT_TOTALS_MAX_DESACCORD:.0%} (avant shrink)"
        )
    if FOOT_XI_PROBABLE_ACTIF:
        xi_mode = (
            f"last-{FOOT_XI_RECENT_N} decay={FOOT_XI_RECENT_DECAY:g}"
            if FOOT_XI_RECENT_N > 0
            else "saison"
        )
        skip_rot = "on" if FOOT_XI_MALUS_SKIP_ROTATION else "off"
        log_info(
            f"👥 XI probable H-24 : −{FOOT_XI_MALUS_PAR_ABSENT:.0%}/titulaire "
            f"XI type absent (tolérance {FOOT_XI_TOLERANCE}, cap {FOOT_XI_MALUS_MAX:.0%}) "
            f"| XI={xi_mode} | skip-malus-rotation={skip_rot} — live only (BT N/A)"
        )
    if FOOT_XI_ROTATION_ACTIF:
        log_info(
            f"🔄 Rotation λ : coupe UEFA après −{FOOT_XI_CUP_APRES_MALUS:.0%}, "
            f"fatigue −{FOOT_XI_FATIGUE_MALUS:.0%} "
            f"(avant lineups H-1 ; live only)"
        )
    if FOOT_XI_AUDIT_ACTIF:
        log_info(
            f"📋 Audit XI : Telegram H≤{FOOT_XI_AUDIT_HEURES_MAX:g}h "
            f"(OK si ≤{FOOT_XI_TOLERANCE} erreurs vs officiel)"
        )

    # Détection initiale de la couverture xG + collecte historique des scores
    dernier_retest_xg = None
    dernier_collecte_scores = None
    dernier_dc = None
    dernier_backup = None
    async with aiohttp.ClientSession() as session:
        await detecter_ligues_sans_xg(session)
        for lg in CHAMPIONNATS:
            await collecter_scores_historiques(session, lg, obtenir_saison_api(lg['nom']))
    dernier_retest_xg = datetime.now(timezone.utc)
    dernier_collecte_scores = datetime.now(timezone.utc)

    while True:
        try:
            maintenant = datetime.now(timezone.utc)

            # Backup quotidien de la DB (rotation sur 7 jours)
            if dernier_backup is None or (maintenant - dernier_backup).total_seconds() > 86400:
                try:
                    backup_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backups")
                    os.makedirs(backup_dir, exist_ok=True)
                    date_str = maintenant.strftime("%Y-%m-%d")
                    dest = os.path.join(backup_dir, f"sniper_data_{date_str}.db")
                    # Flush aiosqlite avant la copie
                    async with db_lock:
                        await db_conn.commit()
                    shutil.copy2("sniper_data.db", dest)
                    # Rotation : garder seulement les 7 derniers backups
                    backups = sorted(
                        [f for f in os.listdir(backup_dir) if f.startswith("sniper_data_") and f.endswith(".db")]
                    )
                    for old in backups[:-7]:
                        os.remove(os.path.join(backup_dir, old))
                    log_info(f"💾 Backup DB : {dest} ({len(backups)} fichiers, rotation 7j).")
                except Exception as e:
                    log_info(f"⚠️ Backup DB échoué : {e}")
                dernier_backup = maintenant

            # Retest quotidien xG : si une ligue commence à fournir des xG en cours de saison,
            # le bot le détecte sans redémarrage.
            if dernier_retest_xg is None or (maintenant - dernier_retest_xg).total_seconds() > 86400:
                async with aiohttp.ClientSession() as session:
                    await detecter_ligues_sans_xg(session)
                dernier_retest_xg = maintenant
                log_info("🔄 Retest couverture xG par ligue effectué.")

            # Collecte quotidienne des scores FT pour alimenter l'estimation MLE de ρ
            if dernier_collecte_scores is None or (maintenant - dernier_collecte_scores).total_seconds() > 86400:
                async with aiohttp.ClientSession() as session:
                    for lg in CHAMPIONNATS:
                        await collecter_scores_historiques(session, lg, obtenir_saison_api(lg['nom']))
                dernier_collecte_scores = maintenant
                log_info("📊 Collecte quotidienne des scores FT terminée.")

            # Estimation quotidienne des paramètres Dixon-Coles complets (α, β, γ, ρ par équipe)
            if dernier_dc is None or (maintenant - dernier_dc).total_seconds() > 86400:
                async with aiohttp.ClientSession() as session:
                    for lg in CHAMPIONNATS:
                        saison_lg = obtenir_saison_api(lg['nom'])
                        stats_lg  = await actualiser_stats_ligue(session, lg, saison_lg)
                        if stats_lg:
                            _, _, _, _, mu_h_lg, mu_a_lg = stats_lg
                            dc = await estimer_parametres_dc_complet(
                                lg['id'], saison_lg, mu_h_lg, mu_a_lg)
                            if dc:
                                DC_PARAMS[(lg['id'], saison_lg)] = dc
                                RHO_DYNAMIQUE[(lg['id'], saison_lg)] = dc['rho']
                dernier_dc = maintenant
                log_info("🧮 Paramètres DC complets recalculés pour toutes les ligues.")

            debut_cycle = time.monotonic()
            matchs = await lancer_scan_global_async()
            duree = time.monotonic() - debut_cycle
            pause = calculer_pause(duree)
            log_info(f"😴 Cycle {duree:.0f}s ({matchs} match(s) à venir) — prochain scan dans {pause}s.")
            await asyncio.sleep(pause)
        except Exception as e:
            log_info(f"⚠️ Erreur Critique : {e}")
            await asyncio.sleep(60)

async def rapport_calibration_foot(min_paris: int = 5):
    """Diagnostic Brier + calibration sur paris_log (sans impact live)."""
    from utils import formater_rapport_calibration_texte, preparer_calibration_foot
    import pandas as pd

    global db_lock, db_conn
    if db_conn is None:
        db_lock = asyncio.Lock()
        await init_db()

    async with db_lock:
        async with db_conn.execute(
            """SELECT p_modele AS Prob_Modele, statut AS Statut, edge_detecte AS Edge
               FROM paris_log
               WHERE statut IN ('WON','HALF-WON','LOST','HALF-LOST')
               ORDER BY timestamp ASC"""
        ) as cursor:
            rows = await cursor.fetchall()
            cols = [d[0] for d in cursor.description]

    df_cal = preparer_calibration_foot(pd.DataFrame(rows, columns=cols))
    print(formater_rapport_calibration_texte(
        df_cal, min_paris=min_paris, titre="CALIBRATION FOOT"
    ))


async def _graceful_shutdown(sig_name: str):
    """Ferme la connexion DB proprement avant de quitter."""
    log_info(f"🛑 Signal {sig_name} reçu — fermeture propre en cours...")
    if db_conn:
        await db_conn.close()
        log_info("💾 Connexion DB fermée.")
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    asyncio.get_event_loop().stop()


if __name__ == "__main__":
    import sys
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    if len(sys.argv) > 1 and sys.argv[1] in ("--calibration", "--calib"):
        try:
            loop.run_until_complete(rapport_calibration_foot())
        finally:
            loop.close()
        raise SystemExit(0)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda s=sig: asyncio.ensure_future(_graceful_shutdown(s.name)))
        except NotImplementedError:
            pass  # Windows ne supporte pas add_signal_handler — shutdown propre ignoré
    try:
        loop.run_until_complete(main_loop())
    except KeyboardInterrupt:
        # Sur Windows, add_signal_handler n'est pas supporté → fallback ici
        loop.run_until_complete(_graceful_shutdown("SIGINT"))
    finally:
        loop.close()
