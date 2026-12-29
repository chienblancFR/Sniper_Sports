"""
Sniper tennis ATP — paper trading (moneyline + total jeux).

Usage :
  python tennis_sniper.py --once
  python tennis_sniper.py

Liste les sports `tennis_atp_*` actifs sur The Odds API, blend le modèle avec
Pinnacle no-vig (Shin) : p_final = (1-λ)*p_model + λ*p_market, puis edge / Kelly
sur p_final. Alerte Telegram + journal même en DRY_RUN.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from config_env import env_files_hint, load_project_env

load_project_env("tennis")

from odds_devig import proba_no_vig_shin_2way
from tennis_calib import blend_model_market
from tennis_journal import publier_journal_dashboard
from tennis_params import (
    TENNIS_BANKROLL,
    TENNIS_BEST_OF_DEFAULT,
    TENNIS_DRY_RUN,
    TENNIS_EDGE_MIN,
    TENNIS_JOURNAL_PATH,
    TENNIS_MARKET_BLEND,
    TENNIS_MARKET_BLEND_ML,
    TENNIS_MARKET_BLEND_OU,
    TENNIS_MINUTES_AVANT_TIP,
    TENNIS_PRISE_HEURES_MAX,
    TENNIS_PRISE_HEURES_MIN,
    TENNIS_API_TENNIS_ODDS,
    TENNIS_API_TENNIS_ODDS_DAYS,
    TENNIS_API_TENNIS_ODDS_TZ,
    TENNIS_API_TENNIS_SERVE,
    TENNIS_ESPN_OVERLAY,
    TENNIS_SACKMANN_AUTO_REFRESH,
    TENNIS_SACKMANN_REFRESH_HOURS,
    TENNIS_SCAN_HEURES_AVANCE,
    TENNIS_STATE_CACHE_HOURS,
    TENNIS_STATE_RELOAD_HOURS,
    TENNIS_TOUS_CANDIDATS,
    TENNIS_CLV_NEAR_TIP_MINUTES,
    TENNIS_CLV_NEAR_TIP_SECONDS,
    TENNIS_CLV_TRACK,
)
from tennis_state import TennisLiveState, get_live_state, infer_surface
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

SKIPS_NOM_TENNIS = "journal_skips_tennis.csv"
FICHIER_SKIPS_TENNIS = chemin_skips(SKIPS_NOM_TENNIS)

_ROOT = Path(__file__).resolve().parent

API_ODDS_KEY = os.environ.get("API_ODDS_KEY", "")
TENNIS_TELEGRAM_TOKEN = os.environ.get("TENNIS_TELEGRAM_TOKEN") or os.environ.get(
    "TELEGRAM_TOKEN", ""
)
TENNIS_TELEGRAM_CHAT_ID = os.environ.get("TENNIS_TELEGRAM_CHAT_ID") or os.environ.get(
    "TELEGRAM_CHAT_ID", ""
)
TENNIS_BOOKMAKER = os.environ.get("TENNIS_BOOKMAKER", "pinnacle")
TENNIS_REGIONS = os.environ.get("TENNIS_REGIONS", "eu")
TENNIS_TOUR_PREFIX = os.environ.get("TENNIS_TOUR_PREFIX", "tennis_atp_")
TENNIS_LOOP_SECONDS = float(os.environ.get("TENNIS_LOOP_SECONDS", "300"))
TENNIS_KELLY_FRACTION = float(os.environ.get("TENNIS_KELLY_FRACTION", "0.25"))
TENNIS_MISE_MAX_PCT = float(os.environ.get("TENNIS_MISE_MAX_PCT", "0.02"))
JOURNAL_PATH = Path(TENNIS_JOURNAL_PATH)

JOURNAL_COLS = [
    "Date",
    "EventId",
    "SportKey",
    "Tourney",
    "Surface",
    "PlayerA",
    "PlayerB",
    "Marche",
    "Selection",
    "Cote",
    "FairCote",
    "ProbaModele",
    "ProbaMarche",
    "ProbaFinal",
    "BlendLam",
    "Edge",
    "Mise",
    "DryRun",
    "Statut",
    "CommenceTime",
    "CoteClose",
    "CLV",
    "CLV_OK",
    "Resultat",
    "PnL",
]


def log_tennis(msg: str, level: str = "info") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    prefix = {"warning": "⚠️", "error": "❌"}.get(level, "🎾")
    print(f"[{ts}] {prefix} {msg}", flush=True)


def _env_bool(key: str, default: bool) -> bool:
    return os.environ.get(key, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class EdgeCandidate:
    event_id: str
    sport_key: str
    tourney: str
    surface: str
    player_a: str
    player_b: str
    marche: str  # ML_A / ML_B / OU_over_23.0 / OU_under_23.0
    selection: str
    cote: float
    fair_cote: float
    proba_modele: float
    proba_marche: float
    proba_final: float
    blend_lam: float
    edge: float
    mise: float
    commence_time: str = ""


def kelly_mise(p: float, cote: float, bankroll: float) -> float:
    if cote <= 1.0 or p <= 0:
        return 0.0
    b = cote - 1.0
    k = (b * p - (1.0 - p)) / b
    if k <= 0:
        return 0.0
    frac = max(0.0, min(1.0, TENNIS_KELLY_FRACTION)) * k
    frac = min(frac, TENNIS_MISE_MAX_PCT)
    return round(bankroll * frac, 2)


def list_active_atp_sports() -> list[dict]:
    if not API_ODDS_KEY:
        return []
    url = "https://api.the-odds-api.com/v4/sports/"
    r = requests.get(url, params={"apiKey": API_ODDS_KEY}, timeout=20)
    r.raise_for_status()
    remaining = r.headers.get("x-requests-remaining")
    if remaining is not None:
        log_tennis(f"Odds API quota restant={remaining}")
    out = []
    for s in r.json() or []:
        key = s.get("key") or ""
        if not key.startswith(TENNIS_TOUR_PREFIX):
            continue
        if not s.get("active"):
            continue
        out.append(s)
    return out


def fetch_odds_for_sport(sport_key: str) -> list[dict]:
    if not API_ODDS_KEY:
        return []
    params = {
        "apiKey": API_ODDS_KEY,
        "regions": TENNIS_REGIONS,
        "markets": "h2h,totals",
        "bookmakers": TENNIS_BOOKMAKER,
        "oddsFormat": "decimal",
    }
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    r = requests.get(url, params=params, timeout=20)
    if r.status_code != 200:
        log_tennis(f"Odds {sport_key}: HTTP {r.status_code}", level="warning")
        return []
    remaining = r.headers.get("x-requests-remaining")
    if remaining is not None:
        log_tennis(f"Odds API quota restant={remaining}")
    return r.json() or []


def _player_identity_key(name: str) -> str:
    """
    Identité floue Odds API ↔ API-Tennis :
    « Lukas Neumayer » et « L. Neumayer » → ``l|neumayer``.
    """
    from tennis_state import normalize_player_name

    parts = normalize_player_name(name).split()
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    last = parts[-1]
    initials = "".join(p[0] for p in parts[:-1] if p)
    return f"{initials}|{last}"


def _match_pair_key(
    player_a: str,
    player_b: str,
    commence_time: str | None = "",
) -> str:
    """Clé match stable (jour UTC + 2 joueurs), indépendante de la source cotes."""
    ka = _player_identity_key(player_a)
    kb = _player_identity_key(player_b)
    if not ka or not kb:
        return ""
    if ka > kb:
        ka, kb = kb, ka
    day = (commence_time or "")[:10]
    return f"{day}|{ka}|{kb}"


def _event_pair_key(event: dict) -> str:
    return _match_pair_key(
        event.get("home_team") or "",
        event.get("away_team") or "",
        event.get("commence_time") or "",
    )


def fetch_api_tennis_odds_bundle() -> list[tuple[dict, dict]]:
    """
    Fallback / complément Odds API : Pncl via API-Tennis (ATP 250s etc.).
    Retourne [(sport_meta, event), ...] shape compatible evaluate_event.
    """
    if not TENNIS_API_TENNIS_ODDS:
        return []
    try:
        from tennis_api_tennis import api_tennis_key, fetch_upcoming_odds_events
    except Exception as e:
        log_tennis(f"API-Tennis odds import skip: {e}", level="warning")
        return []
    if not api_tennis_key():
        log_tennis("API_TENNIS_KEY manquante — skip cotes API-Tennis", level="warning")
        return []
    try:
        events = fetch_upcoming_odds_events(
            days_ahead=int(TENNIS_API_TENNIS_ODDS_DAYS),
            bookmaker_key=TENNIS_BOOKMAKER,
            tz_name=TENNIS_API_TENNIS_ODDS_TZ,
        )
    except Exception as e:
        log_tennis(f"API-Tennis odds fetch skip: {e}", level="warning")
        return []
    out: list[tuple[dict, dict]] = []
    for ev in events:
        title = ev.get("sport_title") or "ATP"
        sport = {
            "key": ev.get("sport_key") or "api_tennis_atp",
            "title": title,
            "active": True,
        }
        out.append((sport, ev))
    return out


def _parse_book_markets(event: dict) -> dict | None:
    """Extrait h2h + totals du bookmaker configuré."""
    home = event.get("home_team") or ""
    away = event.get("away_team") or ""
    out = {
        "event_id": event.get("id") or "",
        "home": home,
        "away": away,
        "commence_time": event.get("commence_time"),
        "h2h": {},  # name -> cote
        "totals": {},  # line -> {over, under}
    }
    for book in event.get("bookmakers") or []:
        if book.get("key") != TENNIS_BOOKMAKER:
            continue
        for market in book.get("markets") or []:
            key = market.get("key")
            if key == "h2h":
                for o in market.get("outcomes") or []:
                    name = (o.get("name") or "").strip()
                    if name:
                        out["h2h"][name] = float(o["price"])
            elif key == "totals":
                for o in market.get("outcomes") or []:
                    point = o.get("point")
                    if point is None:
                        continue
                    line = round(float(point), 1)
                    side = str(o.get("name", "")).strip().lower()
                    bucket = out["totals"].setdefault(line, {})
                    if side == "over":
                        bucket["over"] = float(o["price"])
                    elif side == "under":
                        bucket["under"] = float(o["price"])
    if len(out["h2h"]) < 2:
        return None
    return out


def _hours_to_tip(commence_time: str | None) -> float | None:
    if not commence_time:
        return None
    try:
        tip = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
    except ValueError:
        return None
    now = datetime.now(timezone.utc)
    return (tip - now).total_seconds() / 3600.0


def _within_scan_window(commence_time: str | None, heures: float) -> bool:
    """Match encore à venir et tip dans ≤ heures (scan Odds)."""
    delta_h = _hours_to_tip(commence_time)
    if delta_h is None:
        return True
    return 0.0 <= delta_h <= heures


def _within_prise_window(commence_time: str | None) -> tuple[bool, str]:
    """
    Fenêtre de prise paper : tip entre PRISE_HEURES_MIN et PRISE_HEURES_MAX,
    plus filet MINUTES_AVANT_TIP (jamais de quasi-live).
    """
    delta_h = _hours_to_tip(commence_time)
    if delta_h is None:
        return True, ""
    if delta_h > TENNIS_PRISE_HEURES_MAX:
        return False, f"trop tot ({delta_h:.1f}h > {TENNIS_PRISE_HEURES_MAX:.0f}h)"
    if delta_h < TENNIS_PRISE_HEURES_MIN:
        return False, f"trop tard ({delta_h:.1f}h < {TENNIS_PRISE_HEURES_MIN:.0f}h)"
    minutes = delta_h * 60.0
    if minutes < TENNIS_MINUTES_AVANT_TIP:
        return False, f"trop proche tip ({minutes:.0f}min < {TENNIS_MINUTES_AVANT_TIP:.0f}min)"
    return True, ""


def evaluate_event(
    state: TennisLiveState,
    sport: dict,
    event: dict,
    *,
    edge_min: float,
) -> list[EdgeCandidate]:
    parsed = _parse_book_markets(event)
    if parsed is None:
        return []
    if not _within_scan_window(parsed.get("commence_time"), TENNIS_SCAN_HEURES_AVANCE):
        return []

    home = parsed["home"]
    away = parsed["away"]
    # Convention modèle : A = away (visiteur Odds), B = home — peu importe, on mappe par nom
    id_home = state.resolve_player(home)
    id_away = state.resolve_player(away)
    if not id_home or not id_away:
        missing = []
        if not id_home:
            missing.append(home)
        if not id_away:
            missing.append(away)
        log_tennis(f"Joueur(s) non résolu(s): {', '.join(missing)}", level="warning")
        return []

    surface = infer_surface(sport.get("key", ""), sport.get("title", ""))
    commence = parsed.get("commence_time") or ""
    match_date = None
    if commence:
        try:
            tip = datetime.fromisoformat(commence.replace("Z", "+00:00"))
            match_date = int(tip.strftime("%Y%m%d"))
        except ValueError:
            match_date = None
    proj, p_fav = state.project_match(
        id_home,
        id_away,
        surface,
        best_of=TENNIS_BEST_OF_DEFAULT,
        match_date=match_date,
    )

    cotes_h2h = parsed["h2h"]
    cote_home = cotes_h2h.get(home)
    cote_away = cotes_h2h.get(away)
    # parfois le nom ne match pas exactement la clé h2h
    if cote_home is None or cote_away is None:
        vals = list(cotes_h2h.items())
        if len(vals) == 2:
            # associer par normalize
            from tennis_state import normalize_player_name

            nh, na = normalize_player_name(home), normalize_player_name(away)
            for nom, cote in vals:
                nn = normalize_player_name(nom)
                if nn == nh:
                    cote_home = cote
                elif nn == na:
                    cote_away = cote
    if not cote_home or not cote_away:
        return []

    candidates: list[EdgeCandidate] = []
    sport_key = sport.get("key") or ""
    tourney = sport.get("title") or sport_key
    eid = parsed["event_id"]
    use_blend = bool(TENNIS_MARKET_BLEND)
    lam_ml = float(TENNIS_MARKET_BLEND_ML) if use_blend else 0.0
    lam_ou = float(TENNIS_MARKET_BLEND_OU) if use_blend else 0.0

    # --- Moneyline ---
    p_fair_h, p_fair_a = proba_no_vig_shin_2way(cote_home, cote_away)
    if p_fair_h is not None and p_fair_a is not None:
        for side, cote, p_model, p_mkt, name in (
            ("ML_home", cote_home, proj.p_a_win, p_fair_h, home),
            ("ML_away", cote_away, proj.p_b_win, p_fair_a, away),
        ):
            p_final, lam_eff = blend_model_market(p_model, p_mkt, lam_ml)
            edge = p_final * cote - 1.0
            if edge < edge_min:
                if skips_actif("TENNIS"):
                    enregistrer_skip(
                        FICHIER_SKIPS_TENNIS, sport="TENNIS", id_match=eid,
                        pari=f"{side}|{name}", raison="EDGE_SOUS_SEUIL",
                        cote_ref=cote, edge_pct=edge * 100.0, kickoff=commence,
                        exterieur=away, domicile=home, ligue=sport_key, marche=side,
                        selection=name, vraie_cote=(1.0 / p_final if p_final > 1e-12 else None),
                        detail=tourney, edge_min_pct=skips_edge_min_pct("TENNIS"),
                    )
                continue
            fair = 1.0 / p_final if p_final > 1e-12 else None
            if fair is None:
                continue
            candidates.append(
                EdgeCandidate(
                    event_id=eid,
                    sport_key=sport_key,
                    tourney=tourney,
                    surface=surface,
                    player_a=home,
                    player_b=away,
                    marche=side,
                    selection=name,
                    cote=float(cote),
                    fair_cote=round(fair, 3),
                    proba_modele=round(p_model, 4),
                    proba_marche=round(p_mkt, 4),
                    proba_final=round(p_final, 4),
                    blend_lam=round(lam_eff, 3),
                    edge=round(edge, 4),
                    mise=kelly_mise(p_final, float(cote), TENNIS_BANKROLL),
                    commence_time=commence,
                )
            )

    # --- Totaux jeux (proba O/U calibrée si disponible) ---
    for line, sides in parsed["totals"].items():
        co = sides.get("over")
        cu = sides.get("under")
        if not co or not cu:
            continue
        p_over_m = proj.p_over(line)
        p_under_m = proj.p_under(line)
        push = proj.p_push(line)
        if state.totals_calib is not None and state.totals_calib.leaves:
            p_over_m, p_under_m = state.totals_calib.calibrate_under(
                line, p_over_m, p_under_m, p_fav, p_push=push
            )
        elif push > 0:
            live = 1.0 - push
            if live > 1e-9:
                p_over_m = p_over_m / live
                p_under_m = p_under_m / live
        p_over_mkt, p_under_mkt = proba_no_vig_shin_2way(co, cu)
        for marche, cote, p_model, p_mkt, sel in (
            (f"OU_over_{line}", co, p_over_m, p_over_mkt, f"Over {line}"),
            (f"OU_under_{line}", cu, p_under_m, p_under_mkt, f"Under {line}"),
        ):
            p_final, lam_eff = blend_model_market(p_model, p_mkt, lam_ou)
            edge = p_final * cote - 1.0
            if edge < edge_min:
                if skips_actif("TENNIS"):
                    enregistrer_skip(
                        FICHIER_SKIPS_TENNIS, sport="TENNIS", id_match=eid,
                        pari=f"{marche}|{sel}", raison="EDGE_SOUS_SEUIL",
                        cote_ref=cote, edge_pct=edge * 100.0, kickoff=commence,
                        exterieur=away, domicile=home, ligue=sport_key, marche=marche,
                        selection=sel, vraie_cote=(1.0 / p_final if p_final > 1e-12 else None),
                        detail=tourney, edge_min_pct=skips_edge_min_pct("TENNIS"),
                    )
                continue
            fair = 1.0 / p_final if p_final > 1e-12 else None
            if fair is None:
                continue
            candidates.append(
                EdgeCandidate(
                    event_id=eid,
                    sport_key=sport_key,
                    tourney=tourney,
                    surface=surface,
                    player_a=home,
                    player_b=away,
                    marche=marche,
                    selection=sel,
                    cote=float(cote),
                    fair_cote=round(fair, 3),
                    proba_modele=round(p_model, 4),
                    proba_marche=round(float(p_mkt), 4) if p_mkt is not None else 0.0,
                    proba_final=round(p_final, 4),
                    blend_lam=round(lam_eff, 3),
                    edge=round(edge, 4),
                    mise=kelly_mise(p_final, float(cote), TENNIS_BANKROLL),
                    commence_time=commence,
                )
            )
    return candidates


def _marche_family(marche: str) -> str:
    """Famille de marché pour dédup corrélée : ML ou OU."""
    m = (marche or "").strip()
    if m.startswith("OU_") or m.upper().startswith("OU"):
        return "OU"
    return "ML"


def _journal_keys() -> set[tuple[str, str]]:
    """Clés (EventId, Marche) déjà journalisées."""
    keys: set[tuple[str, str]] = set()
    if not JOURNAL_PATH.is_file():
        return keys
    try:
        with JOURNAL_PATH.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                keys.add((row.get("EventId") or "", row.get("Marche") or ""))
    except Exception:
        pass
    return keys


def _journal_families() -> set[tuple[str, str]]:
    """
    (pair_key, ML|OU) déjà pris.

    pair_key flou : évite le double pari Odds API (noms complets) +
    API-Tennis (L. Neumayer) sur le même match / même famille.
    """
    fams: set[tuple[str, str]] = set()
    if not JOURNAL_PATH.is_file():
        return fams
    try:
        with JOURNAL_PATH.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pk = _match_pair_key(
                    row.get("PlayerA") or "",
                    row.get("PlayerB") or "",
                    row.get("CommenceTime") or "",
                )
                if not pk:
                    # repli EventId si noms absents
                    eid = row.get("EventId") or ""
                    if not eid:
                        continue
                    pk = f"eid|{eid}"
                fams.add((pk, _marche_family(row.get("Marche") or "")))
    except Exception:
        pass
    return fams


def _select_candidates(cands: list[EdgeCandidate]) -> list[EdgeCandidate]:
    """
    Par défaut : au plus 1 moneyline + 1 total jeux (meilleur edge) par event.
    TENNIS_TOUS_CANDIDATS=true → tous les edges (paper exhaustif, lignes corrélées).
    """
    if TENNIS_TOUS_CANDIDATS or len(cands) <= 1:
        return cands
    best_ml: EdgeCandidate | None = None
    best_ou: EdgeCandidate | None = None
    for c in cands:
        if _marche_family(c.marche) == "OU":
            if best_ou is None or c.edge > best_ou.edge:
                best_ou = c
        else:
            if best_ml is None or c.edge > best_ml.edge:
                best_ml = c
    out: list[EdgeCandidate] = []
    if best_ml is not None:
        out.append(best_ml)
    if best_ou is not None:
        out.append(best_ou)
    n_drop = len(cands) - len(out)
    if n_drop > 0:
        kept = ", ".join(f"{c.selection}(+{c.edge * 100:.1f}%)" for c in out)
        log_tennis(
            f"Dedup match: garde {kept} — ignore {n_drop} edge(s) corrélé(s) "
            f"| {cands[0].player_a} vs {cands[0].player_b}"
        )
    return out


def _migrate_journal_schema() -> None:
    """
    Réécrit le journal si l'ordre des colonnes ≠ JOURNAL_COLS.

    Sans ça, un append avec CLV_OK avant Resultat sur un CSV où CLV_OK
    est en fin (ou absent) décale Resultat←'NON' et bloque le settle.
    """
    if not JOURNAL_PATH.is_file():
        return
    try:
        with JOURNAL_PATH.open(encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            fields = list(r.fieldnames or [])
            rows = list(r)
    except Exception:
        return
    if fields == JOURNAL_COLS:
        return
    # Répare Resultat=NON parasite sur EN ATTENTE
    for row in rows:
        if (row.get("Statut") or "").strip() == "EN ATTENTE":
            if (row.get("Resultat") or "").strip().upper() == "NON":
                row["Resultat"] = ""
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_COLS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in JOURNAL_COLS})
    log_tennis(
        f"Journal schema migre → {len(JOURNAL_COLS)} cols "
        f"(ancien ordre {len(fields)} cols)"
    )


def append_journal(c: EdgeCandidate, *, dry_run: bool) -> None:
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _migrate_journal_schema()
    exists = JOURNAL_PATH.is_file()
    with JOURNAL_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_COLS)
        if not exists:
            w.writeheader()
        w.writerow(
            {
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "EventId": c.event_id,
                "SportKey": c.sport_key,
                "Tourney": c.tourney,
                "Surface": c.surface,
                "PlayerA": c.player_a,
                "PlayerB": c.player_b,
                "Marche": c.marche,
                "Selection": c.selection,
                "Cote": c.cote,
                "FairCote": c.fair_cote,
                "ProbaModele": c.proba_modele,
                "ProbaMarche": c.proba_marche,
                "ProbaFinal": c.proba_final,
                "BlendLam": c.blend_lam,
                "Edge": round(c.edge * 100, 2),
                "Mise": c.mise,
                "DryRun": "OUI" if dry_run else "NON",
                "Statut": "EN ATTENTE",
                # Seed CoteClose = Cote (comme NHL/NBA) ; tracking pré-tip ensuite
                "CommenceTime": c.commence_time,
                "CoteClose": f"{c.cote:.3f}",
                "CLV": "0.00",
                "CLV_OK": "NON",
                "Resultat": "",
                "PnL": "",
            }
        )
    publier_journal_dashboard()


def send_telegram(c: EdgeCandidate, *, dry_run: bool) -> None:
    if not TENNIS_TELEGRAM_TOKEN or not TENNIS_TELEGRAM_CHAT_ID:
        log_tennis("Telegram non configure — alerte console seule", level="warning")
        return
    # Important : `OU_under_22.5` hors backticks → Telegram Markdown voit `_under_`
    # (italique) → HTTP 400, et l'ancien code ignoraient la réponse.
    prefix = "🧪 *[DRY RUN — PAPER]*\n\n" if dry_run else ""
    msg = (
        prefix
        + f"🎾 *SNIPER TENNIS*\n"
        f"{c.tourney} ({c.surface})\n"
        f"*{c.player_a}* vs *{c.player_b}*\n"
        f"──────────────\n"
        f"Cible : `{c.selection}` (`{c.marche}`)\n"
        f"Cote : *{c.cote}*  |  Fair : *{c.fair_cote}*\n"
        f"Edge : *+{c.edge * 100:.1f}%*  |  Mise paper : *{c.mise} €*\n"
        f"p_model {c.proba_modele:.1%} → p_mkt {c.proba_marche:.1%} "
        f"→ p_final {c.proba_final:.1%} (λ={c.blend_lam:.2f})"
    )
    plain = (
        ("[DRY RUN — PAPER]\n\n" if dry_run else "")
        + f"SNIPER TENNIS\n{c.tourney} ({c.surface})\n"
        f"{c.player_a} vs {c.player_b}\n"
        f"Cible : {c.selection} ({c.marche})\n"
        f"Cote : {c.cote} | Fair : {c.fair_cote}\n"
        f"Edge : +{c.edge * 100:.1f}% | Mise paper : {c.mise} €\n"
        f"p_model {c.proba_modele:.1%} → p_mkt {c.proba_marche:.1%} "
        f"→ p_final {c.proba_final:.1%} (λ={c.blend_lam:.2f})"
    )
    url = f"https://api.telegram.org/bot{TENNIS_TELEGRAM_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={
                "chat_id": TENNIS_TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": "Markdown",
            },
            timeout=10,
        )
        if r.ok:
            return
        r2 = requests.post(
            url,
            json={"chat_id": TENNIS_TELEGRAM_CHAT_ID, "text": plain},
            timeout=10,
        )
        if r2.ok:
            log_tennis(
                f"Telegram OK en plain (Markdown refuse {r.status_code}: "
                f"{(r.text or '')[:120]})",
                level="warning",
            )
        else:
            log_tennis(
                f"Telegram refuse: md={r.status_code} plain={r2.status_code} "
                f"{(r2.text or r.text or '')[:160]}",
                level="warning",
            )
    except Exception as e:
        log_tennis(f"Telegram erreur: {e}", level="warning")


def _process_event_candidates(
    state: TennisLiveState,
    sport: dict,
    event: dict,
    *,
    edge_min: float,
    dry: bool,
    seen: set[tuple[str, str]],
    seen_families: set[tuple[str, str]],
    found: list[EdgeCandidate],
) -> None:
    raw = evaluate_event(state, sport, event, edge_min=edge_min)
    # Filtre fenêtre avant sélection max-edge (sinon un edge hors prise
    # pourrait battre un edge valide dans la fenêtre)
    in_window: list[EdgeCandidate] = []
    for cand in raw:
        ok_prise, why = _within_prise_window(cand.commence_time)
        if not ok_prise:
            log_tennis(
                f"EDGE ignore ({why}): {cand.selection} @ {cand.cote} "
                f"+{cand.edge * 100:.1f}% | {cand.player_a} vs {cand.player_b}"
            )
            if skips_actif("TENNIS"):
                enregistrer_skip(
                    FICHIER_SKIPS_TENNIS, sport="TENNIS", id_match=cand.event_id,
                    pari=f"{cand.marche}|{cand.selection}", raison="FENETRE",
                    cote_ref=cand.cote, edge_pct=cand.edge * 100.0,
                    kickoff=cand.commence_time, exterieur=cand.player_b, domicile=cand.player_a,
                    ligue=cand.sport_key, marche=cand.marche, selection=cand.selection,
                    vraie_cote=cand.fair_cote, detail=why,
                    edge_min_pct=skips_edge_min_pct("TENNIS"),
                )
            continue
        in_window.append(cand)

    retenus_sel = {(c.event_id, c.marche, c.selection) for c in _select_candidates(in_window)}
    for cand in in_window:
        if (cand.event_id, cand.marche, cand.selection) not in retenus_sel and skips_actif("TENNIS"):
            enregistrer_skip(
                FICHIER_SKIPS_TENNIS, sport="TENNIS", id_match=cand.event_id,
                pari=f"{cand.marche}|{cand.selection}", raison="DEDUP",
                cote_ref=cand.cote, edge_pct=cand.edge * 100.0,
                kickoff=cand.commence_time, exterieur=cand.player_b, domicile=cand.player_a,
                ligue=cand.sport_key, marche=cand.marche, selection=cand.selection,
                vraie_cote=cand.fair_cote, edge_min_pct=skips_edge_min_pct("TENNIS"),
            )

    for cand in _select_candidates(in_window):
        dedup = (cand.event_id, cand.marche)
        if dedup in seen:
            continue
        family = _marche_family(cand.marche)
        pair_key = _match_pair_key(
            cand.player_a, cand.player_b, cand.commence_time
        ) or f"eid|{cand.event_id}"
        fam_key = (pair_key, family)
        if not TENNIS_TOUS_CANDIDATS and fam_key in seen_families:
            log_tennis(
                f"EDGE ignore (deja 1 {family} sur ce match): {cand.selection} @ {cand.cote} "
                f"+{cand.edge * 100:.1f}% | {cand.player_a} vs {cand.player_b}"
            )
            if skips_actif("TENNIS"):
                enregistrer_skip(
                    FICHIER_SKIPS_TENNIS, sport="TENNIS", id_match=cand.event_id,
                    pari=f"{cand.marche}|{cand.selection}", raison="FAMILLE_DEJA_PRISE",
                    cote_ref=cand.cote, edge_pct=cand.edge * 100.0,
                    kickoff=cand.commence_time, exterieur=cand.player_b, domicile=cand.player_a,
                    ligue=cand.sport_key, marche=cand.marche, selection=cand.selection,
                    vraie_cote=cand.fair_cote, edge_min_pct=skips_edge_min_pct("TENNIS"),
                )
            continue
        found.append(cand)
        seen.add(dedup)
        seen_families.add(fam_key)
        # Aussi bloquer l'EventId brut (repli journals anciens)
        seen_families.add((f"eid|{cand.event_id}", family))
        log_tennis(
            f"EDGE {cand.selection} @ {cand.cote} "
            f"(fair {cand.fair_cote}) +{cand.edge * 100:.1f}% "
            f"| p {cand.proba_modele:.1%}->{cand.proba_final:.1%} "
            f"(mkt {cand.proba_marche:.1%}, λ={cand.blend_lam:.2f}) "
            f"| {cand.player_a} vs {cand.player_b}"
        )
        append_journal(cand, dry_run=dry)
        skips_marquer_pris(
            FICHIER_SKIPS_TENNIS, "TENNIS", cand.event_id, f"{cand.marche}|{cand.selection}",
        )
        send_telegram(cand, dry_run=dry)


def scan_once(state: TennisLiveState, *, edge_min: float | None = None) -> list[EdgeCandidate]:
    emin = TENNIS_EDGE_MIN if edge_min is None else edge_min
    dry = TENNIS_DRY_RUN if isinstance(TENNIS_DRY_RUN, bool) else _env_bool("TENNIS_DRY_RUN", True)
    sports = list_active_atp_sports() if API_ODDS_KEY else []
    log_tennis(f"{len(sports)} tournoi(s) ATP actif(s) Odds API")
    seen = _journal_keys()
    seen_families = _journal_families()
    found: list[EdgeCandidate] = []
    covered_pairs: set[str] = set()
    n_odds_events = 0
    for sport in sports:
        key = sport.get("key") or ""
        events = fetch_odds_for_sport(key)
        n_odds_events += len(events)
        log_tennis(f"{sport.get('title', key)}: {len(events)} event(s)")
        for event in events:
            pk = _event_pair_key(event)
            if pk:
                covered_pairs.add(pk)
            _process_event_candidates(
                state,
                sport,
                event,
                edge_min=emin,
                dry=dry,
                seen=seen,
                seen_families=seen_families,
                found=found,
            )

    # Complément / fallback : ATP 250s etc. absents de The Odds API
    # Skip si la paire (noms flous) est déjà couverte par Odds API
    if TENNIS_API_TENNIS_ODDS:
        api_bundle = fetch_api_tennis_odds_bundle()
        n_new = 0
        n_skip_dup = 0
        for sport, event in api_bundle:
            pk = _event_pair_key(event)
            if pk and pk in covered_pairs:
                n_skip_dup += 1
                continue
            if pk:
                covered_pairs.add(pk)
            n_new += 1
            _process_event_candidates(
                state,
                sport,
                event,
                edge_min=emin,
                dry=dry,
                seen=seen,
                seen_families=seen_families,
                found=found,
            )
        log_tennis(
            f"API-Tennis odds: {len(api_bundle)} event(s) Pncl, "
            f"{n_new} nouveau(x) (hors Odds API)"
            + (f", {n_skip_dup} doublon(s) noms skips" if n_skip_dup else "")
        )
    elif n_odds_events == 0:
        log_tennis(
            "Aucun event Odds API et TENNIS_API_TENNIS_ODDS=false — rien a scanner",
            level="warning",
        )

    if not found:
        log_tennis("Aucun nouvel edge au-dessus du seuil")
    from tennis_params import TENNIS_AUTO_SETTLE, TENNIS_CLV_TRACK

    if TENNIS_CLV_TRACK:
        try:
            from tennis_clv import reparer_clv_aberrants, traquer_et_actualiser_clv

            reparer_clv_aberrants()
            n_clv = traquer_et_actualiser_clv()
            if n_clv:
                log_tennis(f"CLV pre-tip: {n_clv} cote(s) close maj (gele au tip)")
        except Exception as e:
            log_tennis(f"CLV track skip: {e}", level="warning")
    if TENNIS_AUTO_SETTLE:
        try:
            from tennis_clv import settle_results

            n_set = settle_results()
            if n_set:
                log_tennis(f"Reglement auto: {n_set} pari(s) ML → REGLE")
        except Exception as e:
            log_tennis(f"Settle skip: {e}", level="warning")
    if skips_actif("TENNIS"):
        try:
            from tennis_clv import regler_skips_tennis
            n_sk = regler_skips_tennis(FICHIER_SKIPS_TENNIS)
            publier_skips(FICHIER_SKIPS_TENNIS)
            if n_sk:
                log_tennis(f"Skips fictifs regles: {n_sk}")
        except Exception as e:
            log_tennis(f"Skips settle: {e}", level="warning")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Sniper tennis ATP (paper)")
    parser.add_argument("--once", action="store_true", help="Un seul scan puis exit")
    parser.add_argument("--rebuild-state", action="store_true", help="Force rebuild Elo/serve")
    parser.add_argument(
        "--settle-clv",
        action="store_true",
        help="MAJ cote close + reglement ML + rapport CLV puis exit",
    )
    parser.add_argument(
        "--edge-min",
        type=float,
        default=None,
        help="Seuil edge (défaut TENNIS_EDGE_MIN)",
    )
    args = parser.parse_args()

    if args.settle_clv:
        from tennis_clv import (
            print_report,
            reparer_clv_aberrants,
            settle_results,
            traquer_et_actualiser_clv,
        )

        if not TENNIS_CLV_TRACK:
            log_tennis("TENNIS_CLV_TRACK=false — skip", level="warning")
            return 0
        if not API_ODDS_KEY:
            log_tennis("API_ODDS_KEY manquante pour CLV", level="error")
            return 1
        reparer_clv_aberrants()
        traquer_et_actualiser_clv()  # pre-tip only — jamais de live
        settle_results()
        print_report()
        return 0

    from tennis_api_tennis import api_tennis_key

    if not API_ODDS_KEY and not (TENNIS_API_TENNIS_ODDS and api_tennis_key()):
        log_tennis(
            f"API_ODDS_KEY (ou API_TENNIS_KEY + TENNIS_API_TENNIS_ODDS) manquante — "
            f"verifier {env_files_hint('tennis')}",
            level="error",
        )
        return 1
    if not API_ODDS_KEY:
        log_tennis(
            "API_ODDS_KEY absente — scan cotes via API-Tennis uniquement",
            level="warning",
        )

    dry = TENNIS_DRY_RUN if isinstance(TENNIS_DRY_RUN, bool) else _env_bool("TENNIS_DRY_RUN", True)
    mode = "DRY RUN (paper)" if dry else "LIVE"
    log_tennis(f"Demarrage sniper tennis — mode {mode}")
    if dry:
        log_tennis("TENNIS_DRY_RUN: Telegram paper + journal (pas de mise reelle)")
    log_tennis(f"Journal: {JOURNAL_PATH}")
    log_tennis(
        f"Fenetre: scan ≤{TENNIS_SCAN_HEURES_AVANCE:.0f}h | "
        f"prise {TENNIS_PRISE_HEURES_MIN:.0f}–{TENNIS_PRISE_HEURES_MAX:.0f}h avant tip "
        f"(stop {TENNIS_MINUTES_AVANT_TIP:.0f}min)"
    )
    if TENNIS_TOUS_CANDIDATS:
        log_tennis("Prise: TOUS candidats (plusieurs lignes O/U possibles / match)")
    else:
        log_tennis("Prise: 1 ML + 1 O/U max / match (meilleur edge)")
    if TENNIS_MARKET_BLEND:
        log_tennis(
            f"Market blend ON — λ_ML={TENNIS_MARKET_BLEND_ML:.2f} "
            f"λ_OU={TENNIS_MARKET_BLEND_OU:.2f} (p_final vs cote book)"
        )
    else:
        log_tennis("Market blend OFF — edge sur p_model pur")

    if TENNIS_SACKMANN_AUTO_REFRESH:
        log_tennis(
            f"Sackmann auto-refresh ON — CSV in-season si age ≥ "
            f"{TENNIS_SACKMANN_REFRESH_HOURS:.0f}h ; reload etat chaque "
            f"{TENNIS_STATE_RELOAD_HOURS:.0f}h"
        )
    if TENNIS_ESPN_OVERLAY:
        log_tennis(
            "ESPN overlay ON — Elo/fatigue completes si Sackmann en retard"
        )
    if TENNIS_API_TENNIS_SERVE:
        from tennis_api_tennis import api_tennis_key

        if api_tennis_key():
            log_tennis("API-Tennis serve ON — maj stats 1er/2e service")
        else:
            log_tennis(
                "API-Tennis serve: API_TENNIS_KEY manquante (env/tennis.env)",
                level="warning",
            )
    log_tennis("Chargement etat PIT (Elo + service)…")
    t0 = time.perf_counter()
    state = get_live_state(
        force_rebuild=args.rebuild_state,
        max_age_hours=TENNIS_STATE_CACHE_HOURS,
        persist=True,
        refresh_sackmann=True,
    )
    log_tennis(
        f"Etat pret: {state.n_matches} matchs, {len(state.name_to_id)} noms "
        f"({time.perf_counter() - t0:.1f}s)"
    )
    last_state_load = time.time()

    if args.once:
        scan_once(state, edge_min=args.edge_min)
        return 0

    reload_s = max(300.0, float(TENNIS_STATE_RELOAD_HOURS) * 3600.0)

    def _pause_clv_seconds() -> float:
        """Poll serré près du tip (= dernière cote Pncl avant gel, style NHL dense)."""
        base = float(TENNIS_LOOP_SECONDS)
        if not TENNIS_CLV_TRACK:
            return base
        near_m = float(TENNIS_CLV_NEAR_TIP_MINUTES)
        near_s = float(TENNIS_CLV_NEAR_TIP_SECONDS)
        if near_m <= 0 or near_s <= 0:
            return base
        if not JOURNAL_PATH.is_file():
            return base
        try:
            now = datetime.now(timezone.utc)
            with JOURNAL_PATH.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if (row.get("Statut") or "") != "EN ATTENTE":
                        continue
                    tip_s = row.get("CommenceTime") or ""
                    if not tip_s:
                        continue
                    try:
                        tip = datetime.fromisoformat(tip_s.replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    mins = (tip - now).total_seconds() / 60.0
                    if 0.0 < mins <= near_m:
                        return min(base, near_s)
        except Exception:
            pass
        return base

    while True:
        try:
            if time.time() - last_state_load >= reload_s:
                log_tennis("Reload etat PIT (Sackmann + Elo/service)…")
                t0 = time.perf_counter()
                state = get_live_state(
                    force_rebuild=False,
                    max_age_hours=TENNIS_STATE_CACHE_HOURS,
                    persist=True,
                    refresh_sackmann=True,
                )
                last_state_load = time.time()
                log_tennis(
                    f"Etat recharge: {state.n_matches} matchs "
                    f"({time.perf_counter() - t0:.1f}s)"
                )
            scan_once(state, edge_min=args.edge_min)
        except Exception as e:
            log_tennis(f"Erreur scan: {e}", level="error")
        pause = _pause_clv_seconds()
        if pause < float(TENNIS_LOOP_SECONDS):
            log_tennis(f"Pause {pause:.0f}s (CLV near-tip)…")
        else:
            log_tennis(f"Pause {pause:.0f}s…")
        time.sleep(pause)


if __name__ == "__main__":
    raise SystemExit(main())
