"""
nhl_script_unders_alert.py — Unders Script Betting (NHL)
=======================================================
Chaque run :
  1) rafraîchit les scores NHL
  2) met à jour les priors live (hist / 2X)
  3) scanne le slate (ce soir par défaut)
  4) calcule côte_min = 1 / (P_match - edge_min)
  5) compare Pinnacle U5.5 / U6.5 / U7.5 à la côte min GSAx
  6) envoie Telegram (signaux over×1)
  7) compare les gardiens Rotowire à Daily Faceoff et recalcule si besoin

Usage :
  python nhl_script_unders_alert.py              # ce soir + Telegram
  python nhl_script_unders_alert.py --dry-run    # pas de Telegram
  python nhl_script_unders_alert.py --report --slot 18   # rapport 18h
  python nhl_script_unders_alert.py --report --slot 21   # même rapport + écarts 18h/21h
  python nhl_script_unders_alert.py --watch             # toutes les 5 min, gardiens Confirmed
  python nhl_script_unders_alert.py --watch-once        # un seul passage de surveillance
  python nhl_script_unders_alert.py --daemon            # PA : surveillance dès 16h Paris jusqu'à 06h
  python nhl_script_unders_alert.py --week       # fenêtre multi-jours
  python nhl_script_unders_alert.py --refresh-saison
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from config_env import load_project_env
from odds_devig import proba_no_vig_shin_2way

load_project_env("nhl")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import nhl_sniper_omega as nhl

DB_PATH = os.environ.get("NHL_SCRIPT_K_DB", os.environ.get("NHL_BT_DB", "backtest_nhl.db"))
LINES = [
    float(x.strip())
    for x in os.environ.get("NHL_SCRIPT_LINES", "5.5,6.5,7.5").split(",")
    if x.strip()
]
K_BY_LINE = {
    5.5: float(os.environ.get("NHL_SCRIPT_K_5_5", "150")),
    6.5: float(os.environ.get("NHL_SCRIPT_K_6_5", "100")),
    7.5: float(os.environ.get("NHL_SCRIPT_K_7_5", "200")),
}
EDGE_MIN = float(os.environ.get("NHL_SCRIPT_EDGE_MIN", "0.07"))
TWOX_SHRINK_N = float(os.environ.get("NHL_SCRIPT_TWOX_SHRINK_N", "20"))
CALIB_MIN_ALERTS = 30
CALIB_STATE = Path(os.environ.get("NHL_SCRIPT_CALIB_STATE", "nhl_script_calib_state.json"))
JOURS_AVANCE = int(os.environ.get("NHL_SCRIPT_JOURS_AVANCE", "2"))
TONIGHT_ONLY = os.environ.get("NHL_SCRIPT_TONIGHT_ONLY", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
TELEGRAM_COTE_MIN = os.environ.get("NHL_SCRIPT_TELEGRAM_COTE_MIN", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
GOALIE_ADJ = os.environ.get("NHL_SCRIPT_GOALIE_ADJ", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
DFO_GOALIES = os.environ.get("NHL_SCRIPT_DFO_GOALIES", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
PINNACLE = os.environ.get("NHL_SCRIPT_PINNACLE", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
GSAX_MIN_GP = int(os.environ.get("NHL_SCRIPT_GSAX_MIN_GP", "8"))
ROTOWIRE_GOALIES = os.environ.get("NHL_SCRIPT_ROTOWIRE_GOALIES", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
SNAPSHOTS = Path(os.environ.get("NHL_SCRIPT_REPORT_SNAPSHOTS", "nhl_script_report_snapshots.json"))
COMPARE_MIN = int(os.environ.get("NHL_SCRIPT_COMPARE_MIN", "20"))
WATCH_MINUTES = float(os.environ.get("NHL_SCRIPT_WATCH_MINUTES", "5"))
WATCH_FAST_MINUTES = float(os.environ.get("NHL_SCRIPT_WATCH_FAST_MINUTES", "1"))
WATCH_FAST_BEFORE = int(os.environ.get("NHL_SCRIPT_WATCH_FAST_BEFORE", "45"))
PREALERT = os.environ.get("NHL_SCRIPT_PREALERT", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
PREALERT_CANCEL = os.environ.get("NHL_SCRIPT_PREALERT_CANCEL", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
PINNACLE_RETRIES = int(os.environ.get("NHL_SCRIPT_PINNACLE_RETRIES", "3"))
PINNACLE_CACHE_MINUTES = float(os.environ.get("NHL_SCRIPT_PINNACLE_CACHE_MINUTES", "5"))
MORNING_RECAP = os.environ.get("NHL_SCRIPT_MORNING_RECAP", "true").strip().lower() in (
    "1", "true", "yes", "oui",
)
MORNING_RECAP_HOUR = int(os.environ.get("NHL_SCRIPT_MORNING_RECAP_HOUR", "10"))
CLOSE_FORCE_MIN = int(os.environ.get("NHL_SCRIPT_CLOSE_FORCE_MIN", "15"))
CLOSE_FAST_MINUTES = float(os.environ.get("NHL_SCRIPT_CLOSE_FAST_MINUTES", "1"))
URGENT_MINUTES = int(os.environ.get("NHL_SCRIPT_URGENT_MINUTES", "10"))
WATCH_LOCK = Path(os.environ.get("NHL_SCRIPT_WATCH_LOCK", "nhl_script_watch.lock"))
WATCH_JOURNAL = Path(os.environ.get("NHL_SCRIPT_WATCH_JOURNAL", "journal_script_unders_watch.csv"))
WATCH_RECAP_STATE = Path(os.environ.get("NHL_SCRIPT_WATCH_RECAP_STATE", "nhl_script_watch_recap.json"))
_NEXT_FAST_POLL = False
_NEXT_CLOSE_POLL = False
_PIN_BOARD_CACHE: dict = {"at": 0.0, "board": []}
_LAST_CONFIRMED_IDS: set[str] = set()
_PIN_TEMP_NOTES = {
    "Pinnacle indisponible",
    "Pinnacle match introuvable",
    "Pinnacle absent",
    "Pinnacle ligne absente",
    "Pinnacle désactivé",
    "côte min indisponible",
}
_DFO_CACHE: dict[str, dict[tuple[str, str], dict]] = {}
_DFO_OK: dict[str, bool] = {}
_ESPN_CACHE: dict[str, dict[tuple[str, str], dict]] = {}
_SD_CACHE: dict[str, dict[tuple[str, str], dict]] = {}
_SD_KEY_WARNED = False
_RW_CACHE: dict[tuple[str, str], dict] | None = None
EXCLUDE_TEAMS = {
    t.strip().upper()
    for t in os.environ.get("NHL_SCRIPT_EXCLUDE_TEAMS", "UTA").split(",")
    if t.strip()
}
NHL_TEAMS = set(
    "ANA BOS BUF CGY CAR CHI COL CBJ DAL DET EDM FLA LAK MIN MTL NSH NJD "
    "NYI NYR OTT PHI PIT SJS SEA STL TBL TOR UTA VAN VGK WPG WSH".split()
)
JOURNAL = os.environ.get("NHL_SCRIPT_JOURNAL", "journal_script_unders_nhl.csv")
MEMOIRE = os.environ.get("NHL_SCRIPT_MEMOIRE", "memoire_script_unders_nhl.txt")
SEASON_CACHE = Path(os.environ.get("NHL_SCRIPT_SEASON_CACHE", "nhl_script_season_cache.json"))
PRIORS_LIVE = Path(os.environ.get("NHL_SCRIPT_PRIORS_LIVE", "nhl_script_priors_live.json"))
PRIORS_CSV = Path(os.environ.get("NHL_SCRIPT_PRIORS_LIVE_CSV", "nhl_script_priors_live.csv"))
HEADERS = {"User-Agent": "Mozilla/5.0"}
FINAUX = {"FINAL", "OFF", "OFFICIAL"}


def _log(msg: str) -> None:
    print(f"[script-unders] {msg}", flush=True)


def season_from_date(d: date) -> int:
    return d.year + 1 if d.month >= 9 else d.year


def _pkey(team: str, line: float) -> str:
    return f"{team}|{line:g}"


def _k_for_line(line: float) -> float:
    return float(K_BY_LINE.get(line, 100.0))


def cote_min_requise(p_match: float, edge: float | None = None) -> float | None:
    if edge is None:
        edge = _effective_edge()
    denom = p_match - edge
    if denom <= 1e-9:
        return None
    return 1.0 / denom


def fetch_score_day(day: date) -> list[dict] | None:
    url = f"https://api-web.nhle.com/v1/score/{day.isoformat()}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        _log(f"fetch score {day}: {e}")
        return None
    out = []
    for g in data.get("games") or []:
        home = (g.get("homeTeam") or {}).get("abbrev")
        away = (g.get("awayTeam") or {}).get("abbrev")
        gh = (g.get("homeTeam") or {}).get("score")
        ga = (g.get("awayTeam") or {}).get("score")
        state = (g.get("gameState") or "").upper()
        start = g.get("startTimeUTC") or ""
        gid = str(g.get("id") or "")
        if not home or not away or not gid:
            continue
        total = None
        if state in FINAUX and gh is not None and ga is not None:
            total = int(gh) + int(ga)
        out.append(
            {
                "game_id": gid,
                "season": season_from_date(day),
                "date_utc": start[:10] if start else day.isoformat(),
                "home": home,
                "away": away,
                "total": total,
                "start_utc": start,
                "state": state,
            }
        )
    return out


def refresh_season_cache(full: bool = False) -> list[dict]:
    cache = {"last_date": None, "season": None, "games": []}
    if SEASON_CACHE.is_file():
        cache = json.loads(SEASON_CACHE.read_text(encoding="utf-8"))
    by = {g["game_id"]: g for g in cache.get("games") or []}
    today = datetime.now(timezone.utc).date()
    if full:
        start = date(today.year if today.month >= 9 else today.year - 1, 10, 1)
    else:
        start = today - timedelta(days=4)
        if cache.get("last_date"):
            try:
                start = min(start, date.fromisoformat(cache["last_date"]) - timedelta(days=1))
            except Exception:
                pass
    added = 0
    day = start
    while day <= today:
        rows = fetch_score_day(day)
        if rows is None:
            continue
        for g in rows:
            prev = by.get(g["game_id"])
            if g["total"] is not None and (prev is None or prev.get("total") is None):
                added += 1
            if prev is None or prev.get("total") != g["total"] or prev.get("state") != g["state"]:
                by[g["game_id"]] = g
        day += timedelta(days=1)
    games = sorted(by.values(), key=lambda x: x.get("start_utc") or "")
    SEASON_CACHE.write_text(
        json.dumps(
            {"last_date": today.isoformat(), "season": season_from_date(today), "games": games},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _log(f"Cache scores : {len(games)} matchs, +{added} nouveaux finis")
    return [g for g in games if g.get("total") is not None]


def load_db_games() -> list[dict]:
    if not Path(DB_PATH).is_file():
        return []
    conn = sqlite3.connect(DB_PATH)
    out = []
    for gid, d, h, a, gh, ga in conn.execute(
        "SELECT game_id, date_utc, home, away, gh, ga FROM nhl_games "
        "WHERE gh IS NOT NULL AND ga IS NOT NULL"
    ):
        dd = (d or "")[:10]
        try:
            seas = season_from_date(date.fromisoformat(dd))
        except Exception:
            seas = 2027
        out.append(
            {
                "game_id": str(gid),
                "season": seas,
                "date_utc": dd,
                "home": h,
                "away": a,
                "total": int(gh) + int(ga),
                "start_utc": d or dd,
            }
        )
    conn.close()
    return out


def merge_finished(db: list[dict], season: list[dict]) -> list[dict]:
    by = {g["game_id"]: g for g in db}
    for g in season:
        by[g["game_id"]] = g
    return sorted(by.values(), key=lambda g: g.get("start_utc") or g.get("date_utc") or "")


def load_priors_live() -> dict:
    if not PRIORS_LIVE.is_file():
        return {"applied_game_ids": [], "priors": {}}
    return json.loads(PRIORS_LIVE.read_text(encoding="utf-8"))


def save_priors_live(live: dict) -> None:
    PRIORS_LIVE.write_text(json.dumps(live, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["team", "line", "under_succ", "under_n", "under_pct", "twox_succ", "twox_n", "twox_pct"]
    with PRIORS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in sorted(live.get("priors") or {}):
            pr = live["priors"][key]
            un, us = int(pr.get("under_n") or 0), int(pr.get("under_succ") or 0)
            tn, ts = int(pr.get("twox_n") or 0), int(pr.get("twox_succ") or 0)
            w.writerow(
                {
                    "team": pr.get("team"),
                    "line": pr.get("line"),
                    "under_succ": us,
                    "under_n": un,
                    "under_pct": f"{100 * us / un:.2f}%" if un else "",
                    "twox_succ": ts,
                    "twox_n": tn,
                    "twox_pct": f"{100 * ts / tn:.2f}%" if tn else "",
                }
            )


def update_priors_from_games(live: dict, finished: list[dict]) -> tuple[int, list[dict]]:
    applied = set(live.get("applied_game_ids") or [])
    priors = live.setdefault("priors", {})
    last_over: dict[float, dict[str, bool | None]] = {ln: defaultdict(lambda: None) for ln in LINES}
    updates = newly = 0
    new_games: list[dict] = []
    for g in finished:
        if g.get("total") is None:
            continue
        already = g["game_id"] in applied
        for line in LINES:
            is_under = g["total"] < line
            is_over = not is_under
            for team in (g["home"], g["away"]):
                if already:
                    last_over[line][team] = is_over
                    continue
                pr = priors.get(_pkey(team, line))
                if not pr:
                    last_over[line][team] = is_over
                    continue
                pr["under_n"] = int(pr.get("under_n") or 0) + 1
                if is_under:
                    pr["under_succ"] = int(pr.get("under_succ") or 0) + 1
                prev = last_over[line][team]
                if prev is True:
                    pr["twox_n"] = int(pr.get("twox_n") or 0) + 1
                    if is_over:
                        pr["twox_succ"] = int(pr.get("twox_succ") or 0) + 1
                pr["source"] = "seed+live"
                last_over[line][team] = is_over
                updates += 1
        if not already:
            applied.add(g["game_id"])
            newly += 1
            new_games.append(g)
    live["applied_game_ids"] = sorted(applied)
    _log(f"Priors : {updates} compteurs MAJ sur {newly} match(s) nouveaux")
    return newly, new_games


def build_sequences(finished: list[dict], line: float) -> dict[str, list[tuple[str, int, bool]]]:
    seqs: dict[str, list[tuple[str, int, bool]]] = defaultdict(list)
    for g in finished:
        if g.get("home") not in NHL_TEAMS or g.get("away") not in NHL_TEAMS:
            continue
        und = g["total"] < line
        seas = g.get("season") or season_from_date(date.fromisoformat(str(g["date_utc"])[:10]))
        for team in (g["home"], g["away"]):
            seqs[team].append((g["date_utc"], int(seas), und))
    return seqs


def serie_over(seq: list[tuple[str, int, bool]]) -> int:
    n = 0
    for *_rest, und in reversed(seq):
        if und:
            break
        n += 1
    return n


def under_rate(seq, seasons: set[int]) -> tuple[float | None, int]:
    rows = [u for _d, s, u in seq if s in seasons]
    if not rows:
        return None, 0
    return sum(1 for u in rows if u) / len(rows), len(rows)


def twox_rate(seq, seasons: set[int]) -> tuple[float | None, int]:
    prev = None
    succ = n = 0
    for _d, s, und in seq:
        if s not in seasons:
            prev = not und
            continue
        is_over = not und
        if prev is True:
            n += 1
            if is_over:
                succ += 1
        prev = is_over
    return (succ / n, n) if n else (None, 0)


def _load_calib_state() -> dict:
    if not CALIB_STATE.is_file():
        return {}
    try:
        data = json.loads(CALIB_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _effective_twox_shrink() -> float:
    state = _load_calib_state()
    try:
        return float(state.get("twox_shrink_n", TWOX_SHRINK_N))
    except (TypeError, ValueError):
        return TWOX_SHRINK_N


def _effective_edge() -> float:
    state = _load_calib_state()
    try:
        return float(state.get("edge_min", EDGE_MIN))
    except (TypeError, ValueError):
        return EDGE_MIN


def _league_twox(priors: dict, line: float) -> float | None:
    succ = n = 0
    suffix = f"|{line:g}"
    for key, pr in (priors or {}).items():
        if not str(key).endswith(suffix):
            continue
        n += int(pr.get("twox_n") or 0)
        succ += int(pr.get("twox_succ") or 0)
    if n <= 0:
        return None
    return succ / n


def _shrink_twox(tw: float | None, n: int, league: float | None, shrink_n: float) -> float | None:
    if tw is None:
        return None
    if league is None or shrink_n <= 0 or n <= 0:
        return tw
    w = n / (n + shrink_n)
    return w * tw + (1.0 - w) * league


def team_stats(seq, cur_season: int, line: float, team: str, priors: dict) -> dict:
    hist = {s for _d, s, _u in seq if s < cur_season}
    uh, _nh = under_rate(seq, hist) if hist else (None, 0)
    us, ns = under_rate(seq, {cur_season})
    tw, tw_n = twox_rate(seq, hist if hist else {cur_season})
    pr = priors.get(_pkey(team, line))
    if pr:
        if int(pr.get("under_n") or 0) > 0:
            uh = pr["under_succ"] / pr["under_n"]
        if int(pr.get("twox_n") or 0) > 0:
            tw = pr["twox_succ"] / pr["twox_n"]
            tw_n = int(pr["twox_n"])
    tw = _shrink_twox(tw, int(tw_n or 0), _league_twox(priors, line), _effective_twox_shrink())
    return {"uh": uh, "us": us, "tw": tw, "tw_n": tw_n, "ns": ns, "ser": serie_over(seq)}


def blend(n: int, k: float, saison: float | None, prior: float | None) -> float | None:
    if saison is None and prior is None:
        return None
    if saison is None:
        return prior
    if prior is None or n <= 0:
        return saison
    w = n / (n + k)
    return w * saison + (1.0 - w) * prior


def p_signal(st: dict, k: float) -> float | None:
    if st["tw"] is None:
        return None
    return blend(st["ns"], k, st["us"], 1.0 - st["tw"])


def p_adversaire(st: dict, k: float) -> float | None:
    return blend(st["ns"], k, st["us"], st["uh"])


def _paris_slate_bounds() -> tuple[datetime, datetime]:
    """Fenêtre de la soirée NHL en heure de Paris : 16:00 → 06:00 le lendemain."""
    from zoneinfo import ZoneInfo
    paris = ZoneInfo("Europe/Paris")
    now = datetime.now(paris)
    slate_day = now.date() if now.hour >= 12 else now.date() - timedelta(days=1)
    start = datetime(slate_day.year, slate_day.month, slate_day.day, 16, 0, tzinfo=paris)
    end = start + timedelta(hours=14)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def _watch_window_open() -> bool:
    """Surveillance de 16:00 jusqu'à 06:00 heure de Paris, y compris après minuit."""
    hour = _paris_now().hour
    return hour >= 16 or hour < 6


_SCORE_FETCH_FAILED = False


def fetch_upcoming(jours: int, tonight_only: bool) -> list[dict]:
    global _SCORE_FETCH_FAILED
    _SCORE_FETCH_FAILED = False
    today = datetime.now(timezone.utc).date()
    out: list[dict] = []
    # La veille UTC reste nécessaire après minuit, quand la soirée NHL est encore en cours.
    start_day = today - timedelta(days=1)
    for i in range(jours + 2):
        rows = fetch_score_day(start_day + timedelta(days=i))
        if rows is None:
            _SCORE_FETCH_FAILED = True
            continue
        for g in rows:
            if g.get("total") is not None:
                continue
            if (g.get("state") or "").upper() in FINAUX:
                continue
            out.append(g)
    by = {g["game_id"]: g for g in out}
    games = sorted(by.values(), key=lambda x: x.get("start_utc") or "")
    if not tonight_only:
        return games
    start_win, end_win = _paris_slate_bounds()
    tonight = []
    for g in games:
        try:
            st = datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00"))
        except Exception:
            continue
        if start_win <= st <= end_win:
            tonight.append(g)
    return tonight


_GSAX_LOOKUP: dict[str, dict] | None = None


def _gsax_lookup() -> dict[str, dict]:
    global _GSAX_LOOKUP
    if _GSAX_LOOKUP is not None:
        return _GSAX_LOOKUP
    try:
        rows = nhl.get_goalie_stats()
        _GSAX_LOOKUP = {g["name"].lower(): g for g in rows}
        if not _GSAX_LOOKUP:
            _log("GSAx indisponible : aucun gardien MoneyPuck")
        return _GSAX_LOOKUP
    except Exception as e:
        _log(f"GSAx indisponible : {e}")
        return {}


def _match_goalie(name: str | None, by_name: dict[str, dict]) -> dict | None:
    if not name:
        return None
    key = name.strip().lower()
    if key in by_name:
        return by_name[key]
    for n, g in by_name.items():
        if key in n or n in key:
            return g
    return None


def goalie_delta_p(home: str, away: str, line: float, g_home: str | None, g_away: str | None) -> tuple[float, str]:
    """Delta P(under) sniper : gardiens nommés vs moyens. Retourne (delta, note)."""
    if not GOALIE_ADJ or (not g_home and not g_away):
        return 0.0, ""
    by_name = _gsax_lookup()
    if not by_name:
        return 0.0, ""
    gh = _match_goalie(g_home, by_name)
    ga = _match_goalie(g_away, by_name)
    if not gh and not ga:
        return 0.0, f"gardiens non trouvés ({g_away}/{g_home})"
    try:
        teams = nhl.get_team_stats()
        played = nhl.get_teams_played_yesterday() or set()
        kw = dict(home_is_b2b=home in played, away_is_b2b=away in played)
        gsax_h = float(gh["gsax_per_60"]) if gh else 0.0
        gsax_a = float(ga["gsax_per_60"]) if ga else 0.0
        res = nhl.calculate_master_odds_v4(
            teams, home, away, home_gsax=gsax_h, away_gsax=gsax_a, **kw
        )
        res0 = nhl.calculate_master_odds_v4(
            teams, home, away, home_gsax=0.0, away_gsax=0.0, **kw
        )
        def pcut(r):
            for k, v in (r.get("prob_under_cuts") or {}).items():
                if abs(float(k) - line) < 1e-6:
                    return float(v)
            return None
        p, p0 = pcut(res), pcut(res0)
        if p is None or p0 is None:
            return 0.0, ""
        if ga and gh:
            note = (
                f"GSAx {g_away}/{g_home} "
                f"({ga['gsax_per_60']:+.2f}/{gh['gsax_per_60']:+.2f})"
            )
        else:
            missing = g_away if not ga else g_home
            note = f"GSAx absent {missing}"
        return p - p0, note
    except Exception as e:
        _log(f"goalie adj erreur : {e}")
        return 0.0, ""


def gsax_sample_note(g_away: str | None, g_home: str | None) -> str:
    """Vide si les deux gardiens ont assez de matchs NHL cette saison."""
    by_name = _gsax_lookup()
    problems = []
    for label, name in (("ext", g_away), ("dom", g_home)):
        if not name:
            problems.append(f"{label} gardien inconnu")
            continue
        hit = _match_goalie(name, by_name) if by_name else None
        if not hit:
            problems.append(f"{name} GSAx absent")
            continue
        gp = int(hit.get("games_played") or 0)
        if gp < GSAX_MIN_GP:
            problems.append(f"{name} {gp} GP < {GSAX_MIN_GP}")
    if not problems:
        return ""
    return "échantillon GSAx insuffisant : " + ", ".join(problems)


def _dfo_date_from_start(start_utc: str | None) -> str:
    """Date Daily Faceoff = jour civil US/Eastern du coup d'envoi."""
    try:
        from zoneinfo import ZoneInfo
        st = datetime.fromisoformat(str(start_utc).replace("Z", "+00:00"))
        if st.tzinfo is None:
            st = st.replace(tzinfo=timezone.utc)
        return st.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    except Exception:
        return (start_utc or "")[:10]


def fetch_dfo_goalies(date_str: str) -> dict[tuple[str, str], dict]:
    """Daily Faceoff starting goalies → {(away, home): {g_away, g_home, status}}."""
    if not DFO_GOALIES or not date_str:
        return {}
    if date_str in _DFO_CACHE:
        return _DFO_CACHE[date_str]
    url = f"https://www.dailyfaceoff.com/starting-goalies/{date_str}"
    out: dict[tuple[str, str], dict] = {}
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        m = __import__("re").search(
            r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text
        )
        if not m:
            _log(f"DFO {date_str}: __NEXT_DATA__ absent")
            _DFO_OK[date_str] = False
            _DFO_CACHE[date_str] = out
            return out
        games = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("data") or []
        for g in games:
            away = (g.get("awayTeamAbbreviation") or "").upper()
            home = (g.get("homeTeamAbbreviation") or "").upper()
            ga = (g.get("awayGoalieName") or "").strip() or None
            gh = (g.get("homeGoalieName") or "").strip() or None
            if not away or not home:
                continue
            out[(away, home)] = {
                "g_away": ga,
                "g_home": gh,
                "status_away": g.get("awayNewsStrengthName") or "statut absent",
                "status_home": g.get("homeNewsStrengthName") or "statut absent",
            }
        _log(f"DFO gardiens {date_str}: {len(out)} match(s)")
        _DFO_OK[date_str] = True
    except Exception as e:
        _log(f"DFO gardiens {date_str}: {e}")
        _DFO_OK[date_str] = False
    _DFO_CACHE[date_str] = out
    return out


def fetch_espn_goalies(date_str: str) -> dict[tuple[str, str], dict]:
    """ESPN scoreboard → gardiens et statut Confirmed. Repli si Daily Faceoff est bloqué."""
    if not date_str:
        return {}
    if date_str in _ESPN_CACHE:
        return _ESPN_CACHE[date_str]
    out: dict[tuple[str, str], dict] = {}
    dates_param = date_str.replace("-", "")
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
        f"?dates={dates_param}"
    )
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=20)
        r.raise_for_status()
        for ev in r.json().get("events") or []:
            comp = (ev.get("competitions") or [{}])[0]
            away = home = None
            g_away = g_home = None
            status_away = status_home = "statut absent"
            for c in comp.get("competitors") or []:
                ab = nhl._espn_abbrev_to_nhl((c.get("team") or {}).get("abbreviation"))
                probs = c.get("probables") or []
                starter = next(
                    (p for p in probs if (p.get("name") or "") == "probableStartingGoalie"),
                    probs[0] if probs else None,
                )
                name = None
                status = "statut absent"
                if starter:
                    ath = starter.get("athlete") or {}
                    name = (ath.get("displayName") or ath.get("fullName") or "").strip() or None
                    st = starter.get("status") or {}
                    status = (st.get("name") or st.get("type") or "statut absent").strip()
                    if status.lower() == "confirmed":
                        status = "Confirmed"
                side = (c.get("homeAway") or "").lower()
                if side == "away":
                    away, g_away, status_away = ab, name, status
                elif side == "home":
                    home, g_home, status_home = ab, name, status
            if away and home:
                out[(away, home)] = {
                    "g_away": g_away,
                    "g_home": g_home,
                    "status_away": status_away,
                    "status_home": status_home,
                }
        _log(f"ESPN gardiens {date_str}: {len(out)} match(s)")
    except Exception as e:
        _log(f"ESPN gardiens {date_str}: {e}")
    _ESPN_CACHE[date_str] = out
    return out


def lookup_goalies(game: dict) -> tuple[str | None, str | None, str]:
    """Retourne (gardien_away, gardien_home, note)."""
    g_ext = g_dom = None
    src = ""
    try:
        g_ext, g_dom, _, _, src = nhl.get_rosters_avec_fallback(
            game["game_id"], game["away"], game["home"], game.get("start_utc")
        )
    except Exception as e:
        src = f"erreur gardiens: {e}"
    if g_ext and g_dom:
        return g_ext, g_dom, src or ""

    dfo_day = _dfo_date_from_start(game.get("start_utc"))
    hit = fetch_dfo_goalies(dfo_day).get((game["away"], game["home"]))
    if hit and (hit.get("g_away") or hit.get("g_home")):
        g_ext = g_ext or hit.get("g_away")
        g_dom = g_dom or hit.get("g_home")
        note = (
            f"dfo {hit.get('status_away')}/{hit.get('status_home')}"
        )
        return g_ext, g_dom, note
    for source, table in (
        ("espn", fetch_espn_goalies(dfo_day)),
        ("rotowire", fetch_rotowire_goalies()),
        ("sportsdata", fetch_sportsdata_goalies(dfo_day)),
    ):
        hit = table.get((game["away"], game["home"]))
        if hit and (hit.get("g_away") or hit.get("g_home")):
            g_ext = g_ext or hit.get("g_away")
            g_dom = g_dom or hit.get("g_home")
            note = f"{source} {hit.get('status_away')}/{hit.get('status_home')}"
            return g_ext, g_dom, note
    return g_ext, g_dom, src or "indisponible"


def _goalie_key(name: str | None) -> str:
    if not name:
        return ""
    token = name.strip().lower().split()[-1]
    return "".join(ch for ch in token if ch.isalnum())


def goalies_differ(a_away: str | None, a_home: str | None, b_away: str | None, b_home: str | None) -> bool:
    if not (b_away or b_home):
        return False
    return _goalie_key(a_away) != _goalie_key(b_away) or _goalie_key(a_home) != _goalie_key(b_home)


def fetch_rotowire_goalies() -> dict[tuple[str, str], dict]:
    """Rotowire NHL lineups → {(away, home): {g_away, g_home, status}}."""
    global _RW_CACHE
    if not ROTOWIRE_GOALIES:
        return {}
    if _RW_CACHE is not None:
        return _RW_CACHE
    out: dict[tuple[str, str], dict] = {}
    try:
        r = requests.get(
            "https://www.rotowire.com/hockey/nhl-lineups.php",
            headers=HEADERS,
            timeout=25,
        )
        r.raise_for_status()
        blocks = r.text.split('<div class="lineup is-nhl">')[1:]
        re = __import__("re")
        for block in blocks:
            abbrs = re.findall(r'class="lineup__abbr">([A-Z]{2,3})</div>', block)
            if len(abbrs) < 2:
                continue
            names = re.findall(
                r'lineup__player-highlight-name">\s*<a[^>]*>([^<]+)</a>',
                block,
            )
            statuses = re.findall(
                r"lineup__player-highlight.*?(Expected|Confirmed|Likely|Probable|Unconfirmed)",
                block,
                flags=re.S,
            )
            if len(names) < 2:
                continue
            away, home = abbrs[0].upper(), abbrs[1].upper()
            out[(away, home)] = {
                "g_away": names[0].strip() or None,
                "g_home": names[1].strip() or None,
                "status_away": statuses[0] if statuses else "statut absent",
                "status_home": statuses[1] if len(statuses) > 1 else "statut absent",
            }
        _log(f"Rotowire gardiens : {len(out)} match(s)")
    except Exception as e:
        _log(f"Rotowire gardiens : {e}")
    _RW_CACHE = out
    return out


def fetch_sportsdata_goalies(date_str: str) -> dict[tuple[str, str], dict]:
    """SportsData starting goalies. Inactif tant que NHL_SPORTSDATA_KEY est vide."""
    global _SD_KEY_WARNED
    if not date_str:
        return {}
    if date_str in _SD_CACHE:
        return _SD_CACHE[date_str]
    out: dict[tuple[str, str], dict] = {}
    if not getattr(nhl, "NHL_SPORTSDATA_KEY", ""):
        if not _SD_KEY_WARNED:
            _log("SportsData gardiens : clé absente, source ignorée")
            _SD_KEY_WARNED = True
        _SD_CACHE[date_str] = out
        return out
    try:
        raw = nhl.fetch_sportsdata_starting_goalies(date_str)
        for key, hit in (raw or {}).items():
            out[key] = {
                "g_away": hit.get("g_away"),
                "g_home": hit.get("g_home"),
                "status_away": "Confirmed" if hit.get("confirmed_away") else "Expected",
                "status_home": "Confirmed" if hit.get("confirmed_home") else "Expected",
            }
        _log(f"SportsData gardiens {date_str}: {len(out)} match(s)")
    except Exception as e:
        _log(f"SportsData gardiens {date_str}: {e}")
    _SD_CACHE[date_str] = out
    return out


def lookup_rotowire(game: dict) -> dict | None:
    return fetch_rotowire_goalies().get((game["away"], game["home"]))


def apply_rotowire(row: dict, game: dict) -> None:
    """Si Rotowire nomme d'autres gardiens, recalcule la côte min GSAx."""
    hit = lookup_rotowire(game)
    if not hit:
        row["rotowire_note"] = ""
        return
    rw_away, rw_home = hit.get("g_away"), hit.get("g_home")
    dfo_away = row.get("goalie_away")
    dfo_home = row.get("goalie_home")
    status = f"{hit.get('status_away')}/{hit.get('status_home')}"
    row["rotowire"] = f"{rw_away or '?'} / {rw_home or '?'} ({status})"
    if not goalies_differ(dfo_away, dfo_home, rw_away, rw_home):
        row["rotowire_note"] = ""
        return
    delta, gnote = goalie_delta_p(game["home"], game["away"], row["line"], rw_home, rw_away)
    p_adj = min(0.99, max(0.01, row["p_match"] + delta)) if delta else row["p_match"]
    cmin = cote_min_requise(p_adj) if delta else row.get("cote_min")
    row["dfo_goalies"] = row.get("goalies")
    row["dfo_cote_min_gsax"] = row.get("cote_min_gsax")
    row["goalie_away"] = rw_away
    row["goalie_home"] = rw_home
    row["goalies"] = f"{rw_away or '?'} / {rw_home or '?'}"
    row["delta_gsax"] = delta
    row["p_adj"] = p_adj
    row["cote_min_gsax"] = cmin
    row["gsax_skip"] = gsax_sample_note(rw_away, rw_home)
    row["goalie_note"] = (
        f"Rotowire ≠ Daily Faceoff ({row.get('dfo_goalies')}) | {gnote}"
    ).strip(" |")
    row["rotowire_note"] = (
        f"Rotowire {rw_away}/{rw_home} ({status}) ≠ DFO {row.get('dfo_goalies')}"
    )
    cote_txt = f"{cmin:.3f}" if cmin else "n/a"
    _log(f"  {game['away']}@{game['home']} U{row['line']} {row['rotowire_note']} → côte min {cote_txt}")


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        st = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None
    if st.tzinfo is None:
        st = st.replace(tzinfo=timezone.utc)
    return st


def _sides_from_markets(markets: list | None) -> tuple[dict[float, float], dict[float, float]]:
    unders: dict[float, float] = {}
    overs: dict[float, float] = {}
    for market in markets or []:
        if market.get("key") not in ("totals", "alternate_totals"):
            continue
        for outcome in market.get("outcomes") or []:
            name = str(outcome.get("name") or "").lower()
            if name not in ("under", "over"):
                continue
            try:
                point = float(outcome["point"])
                price = float(outcome["price"])
            except (KeyError, TypeError, ValueError):
                continue
            if name == "under":
                unders[point] = price
            else:
                overs[point] = price
    return unders, overs


def _unders_from_markets(markets: list | None) -> dict[float, float]:
    unders, _overs = _sides_from_markets(markets)
    return unders


def _pinnacle_book(event: dict) -> dict | None:
    return next(
        (b for b in event.get("bookmakers") or [] if b.get("key") == "pinnacle"),
        None,
    )


def _redact_secret(text: str) -> str:
    key = os.environ.get("API_ODDS_KEY", "")
    out = str(text)
    if key:
        out = out.replace(key, "***")
    return out


def _pinnacle_get(url: str, params: dict, label: str):
    """GET Pinnacle avec nouvel essai immédiat en cas d'échec réseau ou HTTP."""
    last = None
    attempts = max(1, PINNACLE_RETRIES)
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=20)
            if response.status_code == 200:
                return response
            last = f"HTTP {response.status_code}"
        except Exception as e:
            last = _redact_secret(e)
        if attempt < attempts:
            _log(f"{label} échec ({attempt}/{attempts}) : {last} — nouvel essai")
            time.sleep(2)
    _log(f"{label} indisponible après {attempts} essai(s) : {last}")
    return None


def fetch_pinnacle_board(force: bool = True) -> list[dict]:
    """Une requête totals Pinnacle pour le slate NHL. Les alternates sont chargées ensuite."""
    cache_age = time.time() - float(_PIN_BOARD_CACHE.get("at") or 0)
    cache_limit = max(60.0, PINNACLE_CACHE_MINUTES * 60)
    if (
        not force
        and _PIN_BOARD_CACHE.get("board")
        and cache_age < cache_limit
    ):
        _log(f"Pinnacle : réutilisation du slate ({cache_age:.0f}s)")
        return _PIN_BOARD_CACHE["board"]
    if not PINNACLE:
        _log("Pinnacle désactivé (NHL_SCRIPT_PINNACLE=false)")
        return []
    key = os.environ.get("API_ODDS_KEY", "")
    if not key:
        _log("API_ODDS_KEY absente — pas de comparaison Pinnacle")
        return []
    response = _pinnacle_get(
        "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds/",
        {
            "apiKey": key,
            "regions": "eu",
            "markets": "totals",
            "bookmakers": "pinnacle",
            "oddsFormat": "decimal",
        },
        "Pinnacle",
    )
    if response is None:
        return []
    board = []
    for ev in response.json() or []:
        pin = _pinnacle_book(ev)
        unders, overs = _sides_from_markets(pin.get("markets") if pin else [])
        board.append(
            {
                "id": ev.get("id"),
                "away": ev.get("away_team") or "",
                "home": ev.get("home_team") or "",
                "commence": ev.get("commence_time") or "",
                "pinnacle": bool(pin),
                "unders": unders,
                "overs": overs,
                "alts_loaded": False,
            }
        )
    _log(f"Pinnacle slate : {len(board)} match(s)")
    if not board:
        _log("Pinnacle : aucun match renvoyé")
    _PIN_BOARD_CACHE["at"] = time.time()
    _PIN_BOARD_CACHE["board"] = board
    return board


def _event_matches(ev: dict, game: dict) -> bool:
    away_ok = ev.get("away") in set(nhl._noms_odds_pour_equipe(game["away"]))
    home_ok = ev.get("home") in set(nhl._noms_odds_pour_equipe(game["home"]))
    if not away_ok:
        away_ok = nhl._nom_odds_vers_primaire(ev.get("away") or "") == nhl.NHL_TEAMS_MAPPING.get(game["away"])
    if not home_ok:
        home_ok = nhl._nom_odds_vers_primaire(ev.get("home") or "") == nhl.NHL_TEAMS_MAPPING.get(game["home"])
    if not (away_ok and home_ok):
        return False
    st = _parse_utc(game.get("start_utc"))
    ct = _parse_utc(ev.get("commence"))
    if st and ct and abs((st - ct).total_seconds()) > 3 * 3600:
        return False
    return True


def load_pinnacle_alternates(ev: dict) -> None:
    if ev.get("alts_loaded") or not ev.get("id") or not ev.get("pinnacle"):
        return
    key = os.environ.get("API_ODDS_KEY", "")
    if not key:
        ev["alts_loaded"] = True
        return
    response = _pinnacle_get(
        f"https://api.the-odds-api.com/v4/sports/icehockey_nhl/events/{ev['id']}/odds",
        {
            "apiKey": key,
            "regions": "eu",
            "markets": "alternate_totals",
            "bookmakers": "pinnacle",
            "oddsFormat": "decimal",
        },
        f"Pinnacle alternates {ev.get('away')}@{ev.get('home')}",
    )
    if response is None:
        return
    pin = _pinnacle_book(response.json() or {})
    if not pin:
        _log(f"Pinnacle alternates absents {ev.get('away')}@{ev.get('home')}")
        ev["alts_loaded"] = True
        return
    unders, overs = _sides_from_markets(pin.get("markets"))
    ev["unders"].update(unders)
    ev.setdefault("overs", {}).update(overs)
    ev["alts_loaded"] = True


def attach_pinnacle(results: list[dict], force: bool = True) -> None:
    """Ajoute cote Pinnacle et verdict jouable (book ≥ côte min GSAx)."""
    board = fetch_pinnacle_board(force=force)
    by_game: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_game[row["game_id"]].append(row)

    for rows in by_game.values():
        game = rows[0]
        hit = next((ev for ev in board if _event_matches(ev, game)), None)
        if hit:
            load_pinnacle_alternates(hit)
        for row in rows:
            ref = row.get("cote_min_gsax") or row.get("cote_min")
            price = None
            note = "Pinnacle indisponible"
            if not PINNACLE:
                note = "Pinnacle désactivé"
            elif hit is None:
                note = "Pinnacle match introuvable"
            elif not hit.get("pinnacle"):
                note = "Pinnacle absent"
            else:
                price = (hit.get("unders") or {}).get(float(row["line"]))
                if price is None:
                    note = "Pinnacle ligne absente"
                elif ref is None:
                    note = "côte min indisponible"
                elif row.get("gsax_skip"):
                    note = row["gsax_skip"]
                elif price + 1e-9 >= float(ref):
                    note = "jouable"
                else:
                    note = "sous la côte min"
            if row.get("gsax_skip"):
                note = row["gsax_skip"]
            row["pinnacle"] = price
            row["pinnacle_over"] = (
                (hit.get("overs") or {}).get(float(row["line"])) if hit else None
            )
            row["pinnacle_note"] = note
            row["playable"] = note == "jouable"


def deja_alerte(key: str) -> bool:
    if not os.path.isfile(MEMOIRE):
        return False
    with open(MEMOIRE, encoding="utf-8") as f:
        return any(line.strip() == key for line in f)


def enregistrer_alerte(key: str) -> None:
    with open(MEMOIRE, "a", encoding="utf-8") as f:
        f.write(key + "\n")


def envoyer_telegram(msg: str) -> bool:
    token = os.environ.get("TELEGRAM_TOKEN", "")
    # Canal dédié Script Unders. Pas de repli vers TELEGRAM_CHAT_ID, pour ne pas mélanger les méthodes.
    chat = os.environ.get("NHL_SCRIPT_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        _log("Telegram Script Unders absent — message non envoyé")
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": msg, "parse_mode": "Markdown"},
            timeout=10,
        )
        body = {}
        try:
            body = resp.json()
        except Exception:
            body = {}
        if not body.get("ok"):
            _log("Telegram Script Unders : envoi refusé")
            return False
        return True
    except Exception as e:
        _log(f"Telegram erreur : {e}")
        return False


def append_journal(rows: list[dict]) -> None:
    path = Path(JOURNAL)
    existe = path.is_file()
    fields = [
        "Date", "ID_Match", "Start", "Home", "Away", "Line", "Signals",
        "P_Match", "Cote_Min", "Cote_Min_GSAx", "Goalies", "Note",
    ]
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not existe:
            w.writeheader()
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        for r in rows:
            w.writerow({"Date": now, **r})


def _hit_both_confirmed(hit: dict | None) -> bool:
    if not hit:
        return False
    status_away = (hit.get("status_away") or "").strip()
    status_home = (hit.get("status_home") or "").strip()
    return (
        status_away == "Confirmed"
        and status_home == "Confirmed"
        and bool(hit.get("g_away"))
        and bool(hit.get("g_home"))
    )


def _hit_note(source: str, hit: dict | None) -> str:
    if not hit:
        return f"{source} absent"
    status_away = (hit.get("status_away") or "statut absent").strip()
    status_home = (hit.get("status_home") or "statut absent").strip()
    return (
        f"{source} {hit.get('g_away') or '?'} ({status_away}) / "
        f"{hit.get('g_home') or '?'} ({status_home})"
    )


def dfo_both_confirmed(game: dict) -> tuple[bool, str | None, str | None, str]:
    """Vrai si une source marque les deux gardiens Confirmed.

    Ordre : Daily Faceoff, ESPN, Rotowire, SportsData.
    Une source en panne n'empêche pas les suivantes.
    """
    day = _dfo_date_from_start(game.get("start_utc"))
    pair = (game["away"], game["home"])
    sources = (
        ("Daily Faceoff", fetch_dfo_goalies(day).get(pair)),
        ("ESPN", fetch_espn_goalies(day).get(pair)),
        ("Rotowire", fetch_rotowire_goalies().get(pair)),
        ("SportsData", fetch_sportsdata_goalies(day).get(pair)),
    )
    seen = None
    for source, hit in sources:
        if _hit_both_confirmed(hit):
            return True, hit.get("g_away"), hit.get("g_home"), _hit_note(source, hit)
        if hit and seen is None:
            seen = _hit_note(source, hit)
    return False, None, None, seen or "aucune source gardiens"


def evaluate(
    upcoming: list[dict],
    finished: list[dict],
    priors: dict,
    require_confirmed: bool = False,
) -> list[dict]:
    cur = season_from_date(datetime.now(timezone.utc).date())
    results: list[dict] = []
    goalie_cache: dict[str, tuple[str | None, str | None, str]] = {}

    for g in upcoming:
        if require_confirmed:
            ok, g_away, g_home, gnote = dfo_both_confirmed(g)
            if not ok:
                _log(f"  attente Confirmed {g['away']}@{g['home']} : {gnote}")
                continue
            gnote = f"Confirmed/Confirmed | {gnote}"
        else:
            if g["game_id"] not in goalie_cache:
                goalie_cache[g["game_id"]] = lookup_goalies(g)
            g_away, g_home, gnote = goalie_cache[g["game_id"]]

        for line in LINES:
            k = _k_for_line(line)
            seqs = build_sequences(finished, line)
            st_h = team_stats(seqs.get(g["home"], []), cur, line, g["home"], priors)
            st_a = team_stats(seqs.get(g["away"], []), cur, line, g["away"], priors)
            signals = []
            if st_a["ser"] == 1 and g["away"] not in EXCLUDE_TEAMS:
                signals.append(g["away"])
            if st_h["ser"] == 1 and g["home"] not in EXCLUDE_TEAMS:
                signals.append(g["home"])
            if not signals:
                continue

            home_is = g["home"] in signals
            away_is = g["away"] in signals
            if home_is and away_is:
                ph, pa = p_signal(st_h, k), p_signal(st_a, k)
                mode = "both_2x"
            elif home_is:
                ph, pa = p_signal(st_h, k), p_adversaire(st_a, k)
                mode = f"signal={g['home']}"
            else:
                ph, pa = p_adversaire(st_h, k), p_signal(st_a, k)
                mode = f"signal={g['away']}"
            if ph is None or pa is None:
                continue
            p_match = min(ph, pa)
            cmin = cote_min_requise(p_match)
            delta, gnote2 = goalie_delta_p(g["home"], g["away"], line, g_home, g_away)
            p_adj = min(0.99, max(0.01, p_match + delta)) if delta else p_match
            cmin_g = cote_min_requise(p_adj) if delta else cmin
            results.append(
                {
                    "game_id": g["game_id"],
                    "start_utc": g["start_utc"],
                    "home": g["home"],
                    "away": g["away"],
                    "line": line,
                    "signals": signals,
                    "mode": mode,
                    "p_home": ph,
                    "p_away": pa,
                    "p_match": p_match,
                    "p_adj": p_adj,
                    "cote_min": cmin,
                    "cote_min_gsax": cmin_g,
                    "delta_gsax": delta,
                    "goalies": f"{g_away or '?'} / {g_home or '?'}",
                    "goalie_away": g_away,
                    "goalie_home": g_home,
                    "goalie_note": (gnote + (" | " + gnote2 if gnote2 else "")).strip(" |"),
                    "gsax_skip": gsax_sample_note(g_away, g_home),
                }
            )
            apply_rotowire(results[-1], g)
    return results


def format_telegram(rows_for_game: list[dict]) -> str:
    r0 = rows_for_game[0]
    lines = [
        f"🏒 *Script Unders* — {r0['away']} @ {r0['home']}",
        f"Signal: `{'+'.join(r0['signals'])}`",
        f"Gardiens: {r0['goalies']}",
    ]
    if r0.get("rotowire_note"):
        lines.append(r0["rotowire_note"])
    for r in sorted(rows_for_game, key=lambda x: x["line"]):
        c0 = f"{r['cote_min']:.3f}" if r["cote_min"] else "n/a"
        cg = f"{r['cote_min_gsax']:.3f}" if r.get("cote_min_gsax") else c0
        extra = ""
        if r.get("delta_gsax"):
            extra = f" → *{cg}* (+GSAx)"
        pin = r.get("pinnacle")
        pin_txt = f"{pin:.3f}" if pin is not None else "n/a"
        verdict = r.get("pinnacle_note") or "Pinnacle n/a"
        lines.append(
            f"Under *{r['line']}* : côte min `{c0}`{extra} "
            f"| Pinnacle `{pin_txt}` *{verdict}* "
            f"(Pmin {r['p_match']:.1%})"
        )
    lines.append("_Joue si Pinnacle ≥ côte min et GSAx des deux gardiens suffisant_")
    return "\n".join(lines)


def _heure_paris(start_utc: str | None) -> str:
    st = _parse_utc(start_utc)
    if not st:
        return "--:--"
    from zoneinfo import ZoneInfo
    return st.astimezone(ZoneInfo("Europe/Paris")).strftime("%H:%M")


def _nom_court(name: str | None) -> str:
    if not name:
        return "?"
    return name.strip().split()[-1]


def _cote_txt(value: float | None) -> str:
    return f"{value:.3f}" if value else "n/a"


def format_daily_report(upcoming: list[dict], results: list[dict]) -> str:
    """Tableau du jour : lignes jouables d'abord, puis le reste du slate."""
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_game[r["game_id"]].append(r)
    day = datetime.now().strftime("%d/%m/%Y")
    playable_rows: list[dict] = []
    other_rows: list[dict] = []
    notes: list[str] = []
    for g in sorted(upcoming, key=lambda x: x.get("start_utc") or ""):
        rows = by_game.get(g["game_id"]) or []
        if not rows:
            continue
        r0 = rows[0]
        if r0.get("rotowire_note"):
            notes.append(r0["rotowire_note"])
        if r0.get("gsax_skip"):
            notes.append(f"{g['away']}@{g['home']} : {r0['gsax_skip']}")
        for r in sorted(rows, key=lambda x: x["line"]):
            (playable_rows if r.get("playable") else other_rows).append(r)

    def table(rows: list[dict]) -> list[str]:
        out = [
            f"{'Heure':<5}  {'Match':<9}  {'Ligne':<5}  {'Min':>5}  {'Pinnacle':>8}  Gardiens",
            f"{'-'*5}  {'-'*9}  {'-'*5}  {'-'*5}  {'-'*8}  {'-'*22}",
        ]
        for r in rows:
            goalies = f"{_nom_court(r.get('goalie_away'))}/{_nom_court(r.get('goalie_home'))}"
            out.append(
                f"{_heure_paris(r.get('start_utc')):<5}  "
                f"{r['away']+'@'+r['home']:<9}  "
                f"{'U'+str(r['line']):<5}  "
                f"{_cote_txt(r.get('cote_min_gsax') or r.get('cote_min')):>5}  "
                f"{_cote_txt(r.get('pinnacle')):>8}  "
                f"{goalies}"
            )
        return out

    lines = [f"Script Unders — lignes jouables", f"{day} · heure de Paris", ""]
    if playable_rows:
        lines.append(f"{len(playable_rows)} ligne(s) jouable(s)")
        lines.append("")
        lines.extend(table(playable_rows))
    else:
        lines.append("Aucune ligne jouable pour le moment.")
    if other_rows:
        lines.extend(["", "Signaux non jouables", ""])
        lines.extend(table(other_rows))
        for r in other_rows:
            verdict = r.get("pinnacle_note") or ""
            if verdict and verdict != "jouable":
                lines.append(
                    f"{r['away']}@{r['home']} U{r['line']} : {verdict}"
                )
    if notes:
        lines.extend(["", "Notes"])
        lines.extend(f"- {note}" for note in notes)
    lines.extend(["", "Jouable si Pinnacle ≥ côte min et GSAx des deux gardiens suffisant."])
    return "\n".join(lines)


def _paris_day() -> str:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/Paris")).date().isoformat()


def _paris_slate_day() -> str:
    """Jour de la soirée NHL : après minuit, on reste sur la date de 16:00."""
    now = _paris_now()
    slate = now.date() if now.hour >= 12 else now.date() - timedelta(days=1)
    return slate.isoformat()


def load_snapshots() -> dict:
    if not SNAPSHOTS.is_file():
        return {"days": {}, "settled": []}
    try:
        data = json.loads(SNAPSHOTS.read_text(encoding="utf-8"))
    except Exception as e:
        _log(f"Snapshots illisibles : {e}")
        return {"days": {}, "settled": []}
    data.setdefault("days", {})
    data.setdefault("settled", [])
    return data


def save_snapshots(data: dict) -> None:
    SNAPSHOTS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _line_key(row: dict) -> str:
    return f"{row['game_id']}|{float(row['line']):g}"


def record_snapshot(slot: str, results: list[dict]) -> dict:
    data = load_snapshots()
    day = _paris_day()
    data["days"].setdefault(day, {})
    data["days"][day][slot] = {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "lines": [
            {
                "game_id": str(r["game_id"]),
                "start_utc": r.get("start_utc"),
                "away": r["away"],
                "home": r["home"],
                "line": float(r["line"]),
                "cote_min": r.get("cote_min_gsax") or r.get("cote_min"),
                "pinnacle": r.get("pinnacle"),
                "playable": bool(r.get("playable")),
                "goalies": r.get("goalies"),
                "verdict": r.get("pinnacle_note"),
            }
            for r in results
        ],
    }
    save_snapshots(data)
    return data


def _clv(prise: float | None, plus_tard: float | None) -> float | None:
    """CLV = cote de 18h / cote plus tardive − 1. Positif = la cote a baissé."""
    if not prise or not plus_tard:
        return None
    return float(prise) / float(plus_tard) - 1.0


def diff_report(day_data: dict) -> list[str]:
    before = {_line_key(x): x for x in (day_data.get("18") or {}).get("lines") or []}
    after = {_line_key(x): x for x in (day_data.get("21") or {}).get("lines") or []}
    if not before:
        return ["Pas de rapport 18h enregistré : écarts indisponibles."]
    lines = ["Écarts depuis 18h", ""]
    changed = 0
    for key in sorted(set(before) | set(after), key=lambda k: (
        (after.get(k) or before.get(k) or {}).get("start_utc") or "",
        k,
    )):
        a, b = before.get(key), after.get(key)
        row = b or a
        label = f"{row['away']}@{row['home']} U{row['line']:g}"
        bits = []
        if a and b:
            if a.get("goalies") != b.get("goalies"):
                bits.append(f"gardiens {a.get('goalies')} → {b.get('goalies')}")
            if a.get("cote_min") and b.get("cote_min") and abs(float(a["cote_min"]) - float(b["cote_min"])) >= 0.001:
                bits.append(f"min {float(a['cote_min']):.3f} → {float(b['cote_min']):.3f}")
            pa, pb = a.get("pinnacle"), b.get("pinnacle")
            if pa and pb and abs(float(pa) - float(pb)) >= 0.001:
                clv = _clv(pa, pb)
                bits.append(f"Pinnacle {float(pa):.3f} → {float(pb):.3f} (CLV {clv:+.1%})")
            elif bool(pa) != bool(pb):
                bits.append(f"Pinnacle {_cote_txt(pa)} → {_cote_txt(pb)}")
            if bool(a.get("playable")) != bool(b.get("playable")):
                bits.append(
                    "devenue jouable" if b.get("playable") else "n'est plus jouable"
                )
        elif a and not b:
            bits.append("signal disparu")
        elif b and not a:
            bits.append("nouveau signal")
        if bits:
            changed += 1
            lines.append(f"{label} : " + " ; ".join(bits))
    if not changed:
        lines.append("Aucun écart de cote, gardien ou verdict depuis 18h.")
    playable_18 = [x for x in before.values() if x.get("playable")]
    clvs = []
    for a in playable_18:
        b = after.get(_line_key(a))
        clv = _clv(a.get("pinnacle"), (b or {}).get("pinnacle"))
        if clv is not None:
            clvs.append(clv)
    lines.append("")
    if clvs:
        lines.append(
            f"CLV provisoire des lignes jouables à 18h : {sum(clvs)/len(clvs):+.1%} "
            f"sur {len(clvs)} ligne(s), prix 21h pris comme repère avant le match."
        )
    else:
        lines.append("CLV provisoire indisponible : prix Pinnacle manquant à 18h ou 21h.")
    return lines


def settle_playable_lines(data: dict, finished: list[dict]) -> list[str]:
    """Clôt les lignes jouables de 18h dès que le score final est connu."""
    done = {row["key"] for row in data.get("settled") or []}
    by_id = {str(g["game_id"]): g for g in finished if g.get("total") is not None}
    fresh = []
    for day, slots in sorted((data.get("days") or {}).items()):
        late = {_line_key(x): x for x in (slots.get("21") or {}).get("lines") or []}
        for row in (slots.get("18") or {}).get("lines") or []:
            if not row.get("playable"):
                continue
            key = f"{day}|{_line_key(row)}"
            if key in done:
                continue
            game = by_id.get(str(row["game_id"]))
            if not game:
                continue
            total = int(game["total"])
            win = total < float(row["line"])
            close = (late.get(_line_key(row)) or {}).get("pinnacle")
            item = {
                "key": key,
                "day": day,
                "game_id": row["game_id"],
                "away": row["away"],
                "home": row["home"],
                "line": row["line"],
                "pinnacle_18": row.get("pinnacle"),
                "pinnacle_21": close,
                "total": total,
                "win": win,
                "clv": _clv(row.get("pinnacle"), close),
                "playable_21": bool((late.get(_line_key(row)) or {}).get("playable")),
            }
            data["settled"].append(item)
            fresh.append(item)
    if fresh:
        save_snapshots(data)
    lines = ["Résultats des lignes jouables à 18h", ""]
    pending = 0
    shown = 0
    settled_keys = {row["key"] for row in data.get("settled") or []}
    for day, slots in sorted((data.get("days") or {}).items()):
        for row in (slots.get("18") or {}).get("lines") or []:
            if not row.get("playable"):
                continue
            key = f"{day}|{_line_key(row)}"
            hit = next((s for s in data["settled"] if s["key"] == key), None)
            if not hit:
                pending += 1
                continue
            if day <= _paris_day():
                shown += 1
                clv = hit.get("clv")
                clv_txt = f"{clv:+.1%}" if clv is not None else "n/a"
                lines.append(
                    f"{day} {hit['away']}@{hit['home']} U{hit['line']:g} : "
                    f"{'gagné' if hit['win'] else 'perdu'} (total {hit['total']}) · CLV {clv_txt}"
                )
    if not shown:
        lines.append("Aucun résultat nouveau.")
    if pending:
        lines.append(f"{pending} ligne(s) encore sans score final.")
    return lines


def compare_when_ready(data: dict) -> list[str]:
    settled = data.get("settled") or []
    lines = ["", "Comparaison cumulée"]
    if len(settled) < COMPARE_MIN:
        lines.append(
            f"{len(settled)}/{COMPARE_MIN} lignes réglées. "
            "La comparaison 18h / 21h s'affichera à partir de ce seuil."
        )
        return lines
    wins = sum(1 for s in settled if s.get("win"))
    clvs = [s["clv"] for s in settled if s.get("clv") is not None]
    kept = [s for s in settled if s.get("playable_21")]
    dropped = [s for s in settled if not s.get("playable_21")]

    def rate(rows: list[dict]) -> str:
        if not rows:
            return "n/a"
        return f"{sum(1 for s in rows if s.get('win'))/len(rows):.0%} ({len(rows)})"

    lines.append(f"Lignes jouables à 18h : {wins}/{len(settled)} gagnées ({wins/len(settled):.0%}).")
    if clvs:
        lines.append(f"CLV moyen 18h → 21h : {sum(clvs)/len(clvs):+.1%} sur {len(clvs)} ligne(s).")
    lines.append(f"Encore jouables à 21h : {rate(kept)}.")
    lines.append(f"Plus jouables à 21h : {rate(dropped)}.")
    return lines


def build_report_message(
    slot: str,
    upcoming: list[dict],
    results: list[dict],
    finished: list[dict],
) -> str:
    data = record_snapshot(slot, results)
    settle_playable_lines(data, finished)
    data = load_snapshots()
    parts = [format_daily_report(upcoming, results)]
    if slot == "21":
        parts.extend(["", *diff_report((data.get("days") or {}).get(_paris_day()) or {})])
    parts.extend(["", *settle_playable_lines(data, finished)])
    parts.extend(compare_when_ready(data))
    parts[0] = parts[0].replace(
        "Script Unders — lignes jouables",
        f"Script Unders — rapport {slot}h",
        1,
    )
    return "\n".join(parts)


def _send_report(msg: str, dry_run: bool, slot: str) -> None:
    key = f"report|{_paris_day()}|{slot}"
    if deja_alerte(key):
        _log(f"Rapport déjà envoyé : {key}")
        return
    _log("Tableau du jour:\n" + msg)
    if dry_run:
        _log("DRY-RUN rapport — Telegram non envoyé")
        return
    # Telegram limite ~4096 caractères
    chunk = msg
    while chunk:
        if not envoyer_telegram(chunk[:3900]):
            _log(f"Telegram rapport non envoyé : {key}")
            return
        chunk = chunk[3900:]
    enregistrer_alerte(key)
    _log(f"Telegram rapport envoyé : {key}")


def _clear_goalie_caches() -> None:
    global _RW_CACHE, _GSAX_LOOKUP
    _DFO_CACHE.clear()
    _DFO_OK.clear()
    _ESPN_CACHE.clear()
    _SD_CACHE.clear()
    getattr(nhl, "_SPORTSDATA_GOALIES_CACHE", {}).clear()
    _RW_CACHE = None
    _GSAX_LOOKUP = None


def _slate_still_open(upcoming: list[dict]) -> bool:
    now = datetime.now(timezone.utc)
    for g in upcoming:
        st = _parse_utc(g.get("start_utc"))
        if st and st > now:
            return True
    return False


def _needs_fast_poll(upcoming: list[dict]) -> bool:
    """Vrai si un match commence bientôt et qu'au moins un gardien n'est pas Confirmed."""
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(minutes=max(1, WATCH_FAST_BEFORE))
    for game in upcoming:
        start = _parse_utc(game.get("start_utc"))
        if not start or not (now < start <= horizon):
            continue
        ok, _ga, _gh, _note = dfo_both_confirmed(game)
        if not ok:
            return True
    return False


def _needs_close_poll() -> bool:
    """Vrai si une alerte jouable concerne un match qui commence dans la fenêtre de clôture."""
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(minutes=max(1, CLOSE_FORCE_MIN))
    for row in _load_watch_journal():
        start = _parse_utc(row.get("Start"))
        if start and now < start <= horizon:
            return True
    return False


def _watch_wait_seconds(elapsed: float) -> float:
    if _NEXT_CLOSE_POLL:
        minutes = CLOSE_FAST_MINUTES
    elif _NEXT_FAST_POLL:
        minutes = WATCH_FAST_MINUTES
    else:
        minutes = WATCH_MINUTES
    return max(5.0, minutes * 60 - elapsed)


def _watch_key(kind: str, row: dict) -> str:
    return f"{kind}|{_paris_slate_day()}|{row['game_id']}|{float(row['line']):g}"


WATCH_JOURNAL_FIELDS = [
    "Slate", "Date", "ID_Match", "Start", "Home", "Away", "Line",
    "Pinnacle", "Cote_Min", "Goalies",
    "Close", "Close_Over", "Close_At", "CLV", "CLEV", "P_Under",
]


def _clv_pct(prise: float | None, close: float | None) -> float | None:
    if not prise or not close:
        return None
    return (float(prise) / float(close) - 1.0) * 100.0


def _clev_pct(prise: float | None, close_under: float | None, close_over: float | None) -> float | None:
    if not prise or not close_under or not close_over:
        return None
    _p_over, p_under = proba_no_vig_shin_2way(float(close_over), float(close_under))
    if p_under is None:
        return None
    return (float(prise) * float(p_under) - 1.0) * 100.0


def _fmt_pct(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _save_watch_journal(rows: list[dict]) -> None:
    with WATCH_JOURNAL.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=WATCH_JOURNAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in WATCH_JOURNAL_FIELDS})


def _record_watch_alert(row: dict) -> None:
    key = f"{_paris_slate_day()}|{row['game_id']}|{float(row['line']):g}"
    existing = set()
    rows = _load_watch_journal()
    for item in rows:
        existing.add(f"{item.get('Slate')}|{item.get('ID_Match')}|{item.get('Line')}")
    if key in existing:
        return
    cote = row.get("cote_min_gsax") or row.get("cote_min")
    prise = float(row["pinnacle"]) if row.get("pinnacle") is not None else None
    over = float(row["pinnacle_over"]) if row.get("pinnacle_over") is not None else None
    rows.append(
        {
            "Slate": _paris_slate_day(),
            "Date": _paris_now().strftime("%Y-%m-%d %H:%M"),
            "ID_Match": row["game_id"],
            "Start": row.get("start_utc") or "",
            "Home": row["home"],
            "Away": row["away"],
            "Line": f"{float(row['line']):g}",
            "Pinnacle": f"{prise:.3f}" if prise is not None else "",
            "Cote_Min": f"{float(cote):.3f}" if cote else "",
            "Goalies": row.get("goalies") or "",
            "Close": f"{prise:.3f}" if prise is not None else "",
            "Close_Over": f"{over:.3f}" if over is not None else "",
            "Close_At": _paris_now().strftime("%Y-%m-%d %H:%M") if prise is not None else "",
            "CLV": _fmt_pct(_clv_pct(prise, prise)),
            "CLEV": _fmt_pct(_clev_pct(prise, prise, over)),
            "P_Under": f"{float(row.get('p_adj') or row.get('p_match')):.4f}" if (row.get("p_adj") or row.get("p_match")) else "",
        }
    )
    _save_watch_journal(rows)


def _update_watch_alert(row: dict) -> None:
    rows = _load_watch_journal()
    slate = _paris_slate_day()
    prise = float(row["pinnacle"]) if row.get("pinnacle") is not None else None
    over = float(row["pinnacle_over"]) if row.get("pinnacle_over") is not None else None
    cote = row.get("cote_min_gsax") or row.get("cote_min")
    for item in rows:
        same_line = item.get("Line") == f"{float(row['line']):g}"
        if item.get("Slate") == slate and str(item.get("ID_Match")) == str(row["game_id"]) and same_line:
            item["Date"] = _paris_now().strftime("%Y-%m-%d %H:%M")
            item["Goalies"] = row.get("goalies") or ""
            item["Pinnacle"] = f"{prise:.3f}" if prise is not None else ""
            item["Cote_Min"] = f"{float(cote):.3f}" if cote else ""
            if prise is not None:
                item["Close"] = f"{prise:.3f}"
            if over is not None:
                item["Close_Over"] = f"{over:.3f}"
            item["Close_At"] = _paris_now().strftime("%Y-%m-%d %H:%M")
            item["CLV"] = _fmt_pct(_clv_pct(prise, prise))
            item["CLEV"] = _fmt_pct(_clev_pct(prise, prise, over))
            p_under = row.get("p_adj") or row.get("p_match")
            item["P_Under"] = f"{float(p_under):.4f}" if p_under else ""
            break
    _save_watch_journal(rows)


def _goalie_sig(goalies: str | None) -> str:
    parts = [p.strip() for p in str(goalies or "").split("/")]
    if len(parts) != 2:
        return ""
    return f"{_goalie_key(parts[0])}/{_goalie_key(parts[1])}"


def _journal_row(game_id, line) -> dict | None:
    slate = _paris_slate_day()
    want = f"{slate}|{game_id}|{float(line):g}"
    for row in _load_watch_journal():
        if f"{row.get('Slate')}|{row.get('ID_Match')}|{row.get('Line')}" == want:
            return row
    return None


def _line_blocked(row: dict) -> bool:
    journal = _journal_row(row["game_id"], row["line"])
    if not journal:
        return False
    void_key = _watch_key("watchvoid", row) + "|" + _goalie_sig(journal.get("Goalies"))
    rearm_key = _watch_key("watchrearm", row) + "|" + _goalie_sig(row.get("goalies"))
    return deja_alerte(void_key) and not deja_alerte(rearm_key)


def _review_alerted_goalies(upcoming: list[dict], priced: list[dict], dry_run: bool) -> None:
    """Si un gardien confirmé change après alerte, bloquer la ligne et prévenir une fois."""
    now = datetime.now(timezone.utc)
    by_game = {str(g["game_id"]): g for g in upcoming}
    priced_by = {(str(r["game_id"]), float(r["line"])): r for r in priced}
    for journal in _load_watch_journal():
        if journal.get("Slate") != _paris_slate_day():
            continue
        start = _parse_utc(journal.get("Start"))
        if not start or start <= now:
            continue
        game = by_game.get(str(journal.get("ID_Match")))
        if not game:
            continue
        line = float(journal["Line"])
        probe = {"game_id": journal["ID_Match"], "line": line, "away": journal.get("Away"), "home": journal.get("Home")}
        ok, g_away, g_home, note = dfo_both_confirmed(game)
        current = f"{g_away or '?'} / {g_home or '?'}"
        changed = (not ok) or _goalie_sig(current) != _goalie_sig(journal.get("Goalies"))
        void_key = _watch_key("watchvoid", probe) + "|" + _goalie_sig(journal.get("Goalies"))
        if changed:
            if deja_alerte(void_key):
                continue
            msg = (
                f"Script Unders — alerte annulée, ne plus jouer\n"
                f"{journal.get('Away')}@{journal.get('Home')} U{line:g}\n"
                f"Gardiens de l'alerte : {journal.get('Goalies')}\n"
                f"Maintenant : {current if ok else note}\n"
                f"Attendre une nouvelle confirmation et un nouveau calcul de cote."
            )
            if dry_run:
                _log("DRY-RUN Telegram:\n" + msg)
                continue
            if not envoyer_telegram(msg):
                _log(f"Telegram non envoyé, nouvel essai plus tard : {void_key}")
                continue
            enregistrer_alerte(void_key)
            _log(f"Telegram envoyé : {void_key}")
            continue
        if not deja_alerte(void_key):
            continue
        fresh = priced_by.get((str(journal.get("ID_Match")), line))
        if not fresh or not fresh.get("playable"):
            continue
        rearm_key = _watch_key("watchrearm", probe) + "|" + _goalie_sig(fresh.get("goalies"))
        if deja_alerte(rearm_key):
            continue
        fresh = dict(fresh)
        fresh["goalies"] = current
        _send_watch_alert(fresh, dry_run, prealert=False, key_override=rearm_key, rearm=True)


def _send_watch_alert(
    row: dict,
    dry_run: bool,
    prealert: bool,
    key_override: str | None = None,
    rearm: bool = False,
) -> None:
    key = key_override or _watch_key("prewatch" if prealert else "watch", row)
    if deja_alerte(key):
        _log(f"Déjà signalé : {key}")
        return
    if not prealert and not rearm and _line_blocked(row):
        _log(f"Ligne bloquée après changement de gardien : {key}")
        return
    cote = row.get("cote_min_gsax") or row.get("cote_min")
    pin = row.get("pinnacle")
    if prealert:
        msg = (
            f"Script Unders — pré-alerte, ne pas jouer encore\n"
            f"{row['away']}@{row['home']} U{row['line']:g}\n"
            f"Côte min {cote:.3f} | Pinnacle {pin:.3f}\n"
            f"Gardiens pas encore tous Confirmed : {row.get('goalies')}\n"
            f"Attendre la confirmation des deux gardiens."
        )
    else:
        titre = "Script Unders — nouvelle ligne jouable" if rearm else "Script Unders — ligne jouable"
        msg = (
            f"{titre}\n"
            f"{row['away']}@{row['home']} U{row['line']:g}\n"
            f"Côte min {cote:.3f} | Pinnacle {pin:.3f}\n"
            f"Gardiens Confirmed : {row.get('goalies')}"
        )
        start = _parse_utc(row.get("start_utc"))
        if start:
            minutes_left = (start - datetime.now(timezone.utc)).total_seconds() / 60.0
            if 0 < minutes_left < URGENT_MINUTES:
                msg += f"\nurgent, moins de {URGENT_MINUTES} minutes"
    if row.get("rotowire_note"):
        msg += "\n" + row["rotowire_note"]
    if dry_run:
        _log("DRY-RUN Telegram:\n" + msg)
        return
    if not envoyer_telegram(msg):
        _log(f"Telegram non envoyé, nouvel essai plus tard : {key}")
        return
    enregistrer_alerte(key)
    if not prealert:
        if rearm:
            _update_watch_alert(row)
        else:
            _record_watch_alert(row)
    _log(f"Telegram envoyé : {key}")


def _cancel_started_prealerts(games: list[dict], dry_run: bool) -> None:
    """Annule une pré-alerte si le match a commencé sans alerte jouable."""
    if not PREALERT or not PREALERT_CANCEL:
        return
    for game in games:
        for line in LINES:
            row = {
                "game_id": game["game_id"],
                "away": game["away"],
                "home": game["home"],
                "line": line,
                "pinnacle": None,
                "cote_min": None,
                "cote_min_gsax": None,
                "pinnacle_note": "match commencé",
                "playable": False,
            }
            _cancel_stale_prealerts([row], dry_run)


def _cancel_stale_prealerts(rows: list[dict], dry_run: bool) -> None:
    if not PREALERT or not PREALERT_CANCEL:
        return
    for row in rows:
        pre_key = _watch_key("prewatch", row)
        cancel_key = _watch_key("precancel", row)
        watch_key = _watch_key("watch", row)
        if not deja_alerte(pre_key) or deja_alerte(cancel_key) or deja_alerte(watch_key):
            continue
        if row.get("playable"):
            continue
        note = row.get("pinnacle_note") or ""
        if not note or note in _PIN_TEMP_NOTES:
            _log(f"Pré-alerte conservée, cote encore incertaine : {pre_key} ({note or 'n/a'})")
            continue
        pin = row.get("pinnacle")
        pin_txt = f"{pin:.3f}" if pin is not None else "n/a"
        cote = row.get("cote_min_gsax") or row.get("cote_min")
        cote_txt = f"{float(cote):.3f}" if cote else "n/a"
        msg = (
            f"Script Unders — pré-alerte annulée, ne plus jouer\n"
            f"{row['away']}@{row['home']} U{row['line']:g}\n"
            f"Côte min {cote_txt} | Pinnacle {pin_txt}\n"
            f"{note}"
        )
        if dry_run:
            _log("DRY-RUN Telegram:\n" + msg)
            continue
        if not envoyer_telegram(msg):
            _log(f"Telegram non envoyé, nouvel essai plus tard : {cancel_key}")
            continue
        enregistrer_alerte(cancel_key)
        _log(f"Telegram envoyé : {cancel_key}")


def _load_watch_journal() -> list[dict]:
    if not WATCH_JOURNAL.is_file():
        return []
    with WATCH_JOURNAL.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def refresh_watch_closes(force: bool = False) -> None:
    """Met à jour la dernière cote Pinnacle avant le coup d'envoi, puis CLV et CLEV."""
    rows = _load_watch_journal()
    if not rows:
        return
    now = datetime.now(timezone.utc)
    open_rows = []
    for row in rows:
        start = _parse_utc(row.get("Start"))
        if start and start > now:
            open_rows.append(row)
    if not open_rows:
        if rows and any(key not in rows[0] for key in ("Close", "CLV", "CLEV")):
            _save_watch_journal(rows)
        return
    soon = any(
        (_parse_utc(row.get("Start")) - now).total_seconds() <= CLOSE_FORCE_MIN * 60
        for row in open_rows
        if _parse_utc(row.get("Start"))
    )
    board = fetch_pinnacle_board(force=force or soon)
    if not board:
        _log("Clôture Pinnacle inchangée : dernière cote conservée")
        return
    changed = False
    for row in open_rows:
        game = {
            "away": row.get("Away"),
            "home": row.get("Home"),
            "start_utc": row.get("Start"),
        }
        hit = next((ev for ev in board if _event_matches(ev, game)), None)
        if not hit:
            continue
        load_pinnacle_alternates(hit)
        try:
            line = float(row["Line"])
        except (KeyError, TypeError, ValueError):
            continue
        close = (hit.get("unders") or {}).get(line)
        close_over = (hit.get("overs") or {}).get(line)
        if close is None and close_over is None:
            continue
        if close is not None:
            row["Close"] = f"{float(close):.3f}"
        if close_over is not None:
            row["Close_Over"] = f"{float(close_over):.3f}"
        row["Close_At"] = _paris_now().strftime("%Y-%m-%d %H:%M")
        try:
            prise = float(row["Pinnacle"])
        except (KeyError, TypeError, ValueError):
            prise = None
        try:
            kept_close = float(row["Close"]) if row.get("Close") else None
        except (TypeError, ValueError):
            kept_close = None
        try:
            kept_over = float(row["Close_Over"]) if row.get("Close_Over") else None
        except (TypeError, ValueError):
            kept_over = None
        row["CLV"] = _fmt_pct(_clv_pct(prise, kept_close))
        row["CLEV"] = _fmt_pct(_clev_pct(prise, kept_close, kept_over))
        changed = True
    if changed or any(key not in (rows[0] or {}) for key in ("Close", "CLV", "CLEV")):
        _save_watch_journal(rows)
        _log(f"Clôture Pinnacle mise à jour pour {len(open_rows)} alerte(s) encore avant match")


def _mean_ic(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0, "moy": None, "bas": None, "haut": None}
    moy = sum(values) / n
    if n < 2:
        return {"n": n, "moy": moy, "bas": None, "haut": None}
    var = sum((x - moy) ** 2 for x in values) / (n - 1)
    se = (var ** 0.5) / (n ** 0.5)
    return {"n": n, "moy": moy, "bas": moy - 1.96 * se, "haut": moy + 1.96 * se}


def _fmt_ic(stat: dict, unite: str = "%") -> str:
    if not stat or stat.get("moy") is None:
        return "n/a"
    if stat.get("bas") is None:
        return f"{stat['moy']:+.2f} {unite} (n={stat['n']}, intervalle dès 2 paris)"
    return (
        f"{stat['moy']:+.2f} {unite} "
        f"[{stat['bas']:+.2f} ; {stat['haut']:+.2f}] n={stat['n']}"
    )


def _cumulative_watch_stats(finished: dict) -> list[str]:
    """ROI et CLV cumulés, avec intervalle de confiance 95 %."""
    pnls: list[float] = []
    clvs: list[float] = []
    clevs: list[float] = []
    for row in _load_watch_journal():
        game = finished.get(str(row.get("ID_Match")))
        if not game:
            continue
        try:
            prise = float(row["Pinnacle"])
            line = float(row["Line"])
            total = int(game["total"])
        except (KeyError, TypeError, ValueError):
            continue
        pnls.append((prise - 1.0) if total < line else -1.0)
        try:
            if row.get("CLV") not in (None, ""):
                clvs.append(float(row["CLV"]))
            if row.get("CLEV") not in (None, ""):
                clevs.append(float(row["CLEV"]))
        except (TypeError, ValueError):
            pass
    roi = _mean_ic([p * 100.0 for p in pnls])
    return [
        "Cumul des alertes réglées",
        f"ROI {_fmt_ic(roi)}",
        f"CLV {_fmt_ic(_mean_ic(clvs))}",
        f"CLEV {_fmt_ic(_mean_ic(clevs))}",
        "L'intervalle à 95 % indique si l'écart à 0 peut encore venir du hasard.",
        *_calibration_lines(finished),
    ]


def _settled_calibration(finished: dict) -> dict:
    probs = []
    unders = []
    clevs = []
    for row in _load_watch_journal():
        game = finished.get(str(row.get("ID_Match")))
        if not game:
            continue
        try:
            line = float(row["Line"])
            total = int(game["total"])
        except (KeyError, TypeError, ValueError):
            continue
        unders.append(1.0 if total < line else 0.0)
        try:
            if row.get("P_Under") not in (None, ""):
                probs.append(float(row["P_Under"]))
        except (TypeError, ValueError):
            pass
        try:
            if row.get("CLEV") not in (None, ""):
                clevs.append(float(row["CLEV"]))
        except (TypeError, ValueError):
            pass
    return {
        "n": len(unders),
        "p_moy": (sum(probs) / len(probs)) if probs else None,
        "under_rate": (sum(unders) / len(unders)) if unders else None,
        "clev_moy": (sum(clevs) / len(clevs)) if clevs else None,
        "n_prob": len(probs),
    }


def _calibration_lines(finished: dict) -> list[str]:
    stats = _settled_calibration(finished)
    p_txt = f"{stats['p_moy']:.1%}" if stats["p_moy"] is not None else "n/a"
    u_txt = f"{stats['under_rate']:.1%}" if stats["under_rate"] is not None else "n/a"
    c_txt = f"{stats['clev_moy']:+.2f} %" if stats["clev_moy"] is not None else "n/a"
    lines = [
        "Calibration des alertes réglées",
        f"Probabilité moyenne annoncée : {p_txt}",
        f"Taux d'under obtenu : {u_txt}",
        f"CLEV moyenne : {c_txt}",
    ]
    if stats["n"] < CALIB_MIN_ALERTS:
        lines.append(f"Pas de correction automatique avant {CALIB_MIN_ALERTS} alertes réglées ({stats['n']}/{CALIB_MIN_ALERTS}).")
        return lines
    if (
        stats["p_moy"] is not None
        and stats["under_rate"] is not None
        and stats["p_moy"] - stats["under_rate"] >= 0.05
    ):
        state = _load_calib_state()
        if not state.get("tightened"):
            state["twox_shrink_n"] = _effective_twox_shrink() + 10
            state["tightened"] = "shrink"
            state["n"] = stats["n"]
            CALIB_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            _log(f"Calibration : shrink 2X porté à {state['twox_shrink_n']}")
            lines.append(f"Correction limitée : shrink 2X porté à {state['twox_shrink_n']}.")
        else:
            lines.append("Correction déjà appliquée : pas de second durcissement automatique.")
    else:
        lines.append("Écart sous 5 points : pas de correction automatique.")
    return lines


def _load_recap_state() -> dict:
    if not WATCH_RECAP_STATE.is_file():
        return {}
    try:
        data = json.loads(WATCH_RECAP_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def maybe_morning_recap(dry_run: bool) -> None:
    """Le matin, règle les alertes jouables de la soirée et envoie le bilan une fois."""
    if not MORNING_RECAP:
        return
    now = _paris_now()
    if now.hour < 6 or now.hour >= 16:
        return
    slate = (now.date() - timedelta(days=1)).isoformat()
    state = _load_recap_state()
    if state.get("sent") == slate:
        return
    rows = [r for r in _load_watch_journal() if r.get("Slate") == slate]
    if not rows:
        _log(f"Bilan matin {slate} : aucune alerte jouable")
        if dry_run:
            return
        state["sent"] = slate
        WATCH_RECAP_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    season = refresh_season_cache(full=False)
    finished = {str(g["game_id"]): g for g in merge_finished(load_db_games(), season) if g.get("total") is not None}
    lines = [
        f"Script Unders — bilan du {slate}",
        "",
        "Heure  Match      Ligne  Gardiens                 Prise  Clôture  CLV     CLEV    Résultat",
    ]
    wins = 0
    settled = 0
    pending = 0
    for row in rows:
        game = finished.get(str(row.get("ID_Match")))
        heure = str(row.get("Date") or "")[-5:] or "--:--"
        match = f"{row.get('Away')}@{row.get('Home')}"
        goalies = str(row.get("Goalies") or "?")
        cote = row.get("Pinnacle") or "n/a"
        close = row.get("Close") if row.get("Close") not in (None, "") else "n/a"
        clv = f"{row.get('CLV')}%" if row.get("CLV") not in (None, "") else "n/a"
        clev = f"{row.get('CLEV')}%" if row.get("CLEV") not in (None, "") else "n/a"
        if not game:
            pending += 1
            result = "en cours"
        else:
            total = int(game["total"])
            win = total < float(row["Line"])
            settled += 1
            wins += int(win)
            result = f"{'gagné' if win else 'perdu'} ({total})"
        lines.append(
            f"{heure:<5}  {match:<9}  U{row.get('Line'):<4}  {goalies:<23}  "
            f"{cote:>5}  {close:>7}  {clv:>6}  {clev:>6}  {result}"
        )
    if pending and now.hour < 12:
        _log(f"Bilan matin {slate} : {pending} match(s) encore en cours")
        return
    if settled:
        lines.extend(["", f"{wins}/{settled} gagnée(s)."])
    if pending:
        lines.append(f"{pending} ligne(s) sans score final.")
    lines.extend(["", *_cumulative_watch_stats(finished)])
    msg = "\n".join(lines)
    if dry_run:
        _log("DRY-RUN Telegram:\n" + msg)
        return
    if not envoyer_telegram(msg):
        _log(f"Bilan matin non envoyé : {slate}")
        return
    state["sent"] = slate
    WATCH_RECAP_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"Bilan matin envoyé : {slate}")


def watch_once(dry_run: bool) -> bool:
    """Un passage : pré-alerte si la cote est bonne, alerte seulement si Confirmed."""
    global _NEXT_FAST_POLL, _NEXT_CLOSE_POLL, _LAST_CONFIRMED_IDS
    fast_pass = _NEXT_FAST_POLL
    close_pass = _NEXT_CLOSE_POLL
    _NEXT_FAST_POLL = False
    _NEXT_CLOSE_POLL = False
    _clear_goalie_caches()
    season = refresh_season_cache(full=False)
    finished = merge_finished(load_db_games(), season)
    live = load_priors_live()
    if not live.get("priors"):
        _log("Pas de priors live — surveillance arrêtée")
        return False
    update_priors_from_games(live, finished)
    save_priors_live(live)
    upcoming = fetch_upcoming(JOURS_AVANCE, tonight_only=True)
    if not (_SCORE_FETCH_FAILED and not upcoming):
        refresh_watch_closes(force=close_pass or _needs_close_poll())
    if _SCORE_FETCH_FAILED and not upcoming:
        _log("Scores NHL indisponibles — surveillance conservée, nouvel essai")
        _NEXT_FAST_POLL = fast_pass
        _NEXT_CLOSE_POLL = close_pass or _needs_close_poll()
        return True
    if _SCORE_FETCH_FAILED:
        _log("Scores NHL incomplets — passage sur les matchs déjà récupérés")
    now = datetime.now(timezone.utc)
    started = []
    pending_start = []
    for game in upcoming:
        start = _parse_utc(game.get("start_utc"))
        if start and start <= now:
            started.append(game)
        else:
            pending_start.append(game)
    if started:
        _log(f"Matchs déjà commencés, plus d'alerte : {len(started)}")
        _cancel_started_prealerts(started, dry_run)
    upcoming = pending_start
    _log(f"Surveillance : {len(upcoming)} match(s) ce soir")
    if not upcoming:
        _log("Aucun match à venir dans la fenêtre de ce soir")
        _NEXT_CLOSE_POLL = _needs_close_poll()
        return False
    confirmed_ids: set[str] = set()
    pending_games = []
    for game in upcoming:
        ok, _ga, _gh, note = dfo_both_confirmed(game)
        if ok:
            confirmed_ids.add(str(game["game_id"]))
        else:
            pending_games.append(game)
            if PREALERT:
                _log(f"  pré-alerte possible {game['away']}@{game['home']} : {note}")
    newly_confirmed = confirmed_ids - _LAST_CONFIRMED_IDS
    force_pin = (not fast_pass) or bool(newly_confirmed)
    results = evaluate(upcoming, finished, live["priors"], require_confirmed=True)
    pending: list[dict] = []
    if PREALERT and pending_games:
        pending = evaluate(pending_games, finished, live["priors"], require_confirmed=False)
    priced = results + pending
    if priced:
        attach_pinnacle(priced, force=force_pin)
    playable = [r for r in results if r.get("playable")]
    _log(f"Lignes jouables après Confirmed : {len(playable)}")
    _review_alerted_goalies(upcoming, results, dry_run)
    for r in playable:
        _send_watch_alert(r, dry_run, prealert=False)

    if PREALERT:
        pre_rows = [r for r in pending if r.get("playable")]
        _log(f"Pré-alertes cote bonne, gardiens non confirmés : {len(pre_rows)}")
        for r in pre_rows:
            _send_watch_alert(r, dry_run, prealert=True)
        _cancel_stale_prealerts(priced, dry_run)

    close_poll = _needs_close_poll()
    refresh_watch_closes(force=close_poll)
    _LAST_CONFIRMED_IDS = confirmed_ids
    _NEXT_FAST_POLL = _needs_fast_poll(upcoming)
    _NEXT_CLOSE_POLL = close_poll
    if _NEXT_CLOSE_POLL:
        _log(
            f"Clôture rapide : alerte encore avant match dans les {CLOSE_FORCE_MIN} min, "
            f"prochain passage dans {CLOSE_FAST_MINUTES:g} min"
        )
    elif _NEXT_FAST_POLL:
        _log(
            f"Contrôle rapide : gardien non confirmé dans les {WATCH_FAST_BEFORE} min, "
            f"prochain passage dans {WATCH_FAST_MINUTES:g} min"
        )
    return _slate_still_open(upcoming)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


PA_STATE = Path(os.environ.get("NHL_SCRIPT_PA_STATE", "nhl_script_pa_state.json"))


def _paris_now():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/Paris"))


def _load_pa_state() -> dict:
    if not PA_STATE.is_file():
        return {}
    try:
        data = json.loads(PA_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _save_pa_state(state: dict) -> None:
    PA_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_self(args: list[str]) -> int:
    import subprocess
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    _log("Daemon lance : " + " ".join(args) if args else "Daemon lance : scan du soir")
    proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent))
    return int(proc.returncode)


def daemon_loop(dry_run: bool) -> int:
    """Boucle PythonAnywhere : horaires Europe/Paris, indépendante de l'horloge UTC du serveur."""
    os.chdir(Path(__file__).resolve().parent)
    _log("Daemon Script Unders démarré (heure de Paris)")
    while True:
        started = datetime.now(timezone.utc)
        now = _paris_now()
        try:
            if _watch_window_open():
                watch_once(dry_run)
            else:
                maybe_morning_recap(dry_run)
        except Exception as e:
            _log(f"Daemon erreur : {e}")
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        wait = _watch_wait_seconds(elapsed) if _watch_window_open() else max(5.0, WATCH_MINUTES * 60 - elapsed)
        _log(f"Prochain passage daemon dans {wait:.0f}s")
        time.sleep(wait)


def watch_loop(dry_run: bool) -> int:
    if WATCH_LOCK.is_file():
        try:
            old = int(WATCH_LOCK.read_text(encoding="utf-8").strip() or "0")
        except Exception:
            old = 0
        if old and old != os.getpid() and _pid_alive(old):
            _log(f"Surveillance déjà en cours (pid {old})")
            return 0
    WATCH_LOCK.write_text(str(os.getpid()), encoding="utf-8")
    try:
        while True:
            started = datetime.now(timezone.utc)
            still = watch_once(dry_run)
            if not still:
                _log("Fin de surveillance : plus de match à venir dans la fenêtre")
                return 0
            elapsed = (datetime.now(timezone.utc) - started).total_seconds()
            wait = _watch_wait_seconds(elapsed)
            _log(f"Prochain passage dans {wait:.0f}s")
            time.sleep(wait)
    finally:
        if WATCH_LOCK.is_file():
            try:
                if WATCH_LOCK.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    WATCH_LOCK.unlink()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Alertes unders NHL Script Betting")
    parser.add_argument("--dry-run", action="store_true", help="Pas de Telegram")
    parser.add_argument("--watch", action="store_true", help="Boucle toutes les 5 min jusqu'au slate")
    parser.add_argument("--watch-once", action="store_true", help="Un passage de surveillance")
    parser.add_argument("--daemon", action="store_true", help="Boucle PA : scan, rapports et surveillance")
    parser.add_argument("--report", action="store_true", help="Rapport journalier Telegram (un message)")
    parser.add_argument("--slot", choices=["18", "21"], help="Créneau du rapport : 18 ou 21")
    parser.add_argument("--week", action="store_true", help="Fenêtre multi-jours (pas seulement ce soir)")
    parser.add_argument("--refresh-saison", action="store_true", help="Recharge large des scores")
    parser.add_argument("--jours", type=int, default=JOURS_AVANCE)
    args = parser.parse_args()

    if args.daemon:
        return daemon_loop(args.dry_run)
    if args.watch:
        return watch_loop(args.dry_run)
    if args.watch_once:
        watch_once(args.dry_run)
        return 0

    tonight_only = TONIGHT_ONLY and not args.week
    _log(f"Lignes={LINES} edge={EDGE_MIN:.0%} exclude={sorted(EXCLUDE_TEAMS)} tonight_only={tonight_only}")

    season = refresh_season_cache(full=args.refresh_saison)
    finished = merge_finished(load_db_games(), season)
    live = load_priors_live()
    if not live.get("priors"):
        _log("Pas de priors live — importe d'abord les pastes Script Betting")
        return 1
    newly, new_games = update_priors_from_games(live, finished)
    save_priors_live(live)
    if new_games:
        for g in new_games:
            _log(f"  + {str(g.get('start_utc'))[:16]} {g['away']}@{g['home']} total={g['total']}")

    upcoming = fetch_upcoming(args.jours, tonight_only=tonight_only)
    _log(f"Upcoming : {len(upcoming)} match(s)")
    for g in upcoming:
        _log(f"  {g['start_utc'][:16]} {g['away']}@{g['home']}")

    results = evaluate(upcoming, finished, live["priors"])
    if results:
        attach_pinnacle(results)
    if not results:
        _log("Aucun signal over×1 ce soir")
        if args.report:
            slot = args.slot or ("21" if datetime.now().hour >= 21 else "18")
            _send_report(build_report_message(slot, upcoming, results, finished), args.dry_run, slot)
        return 0

    # console table
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_game[r["game_id"]].append(r)

    _log("Signaux + côtes min :")
    print(f"{'Start':16} {'Match':12} {'Signal':10} {'U5.5':>7} {'U6.5':>7} {'U7.5':>7}")
    for gid, rows in sorted(by_game.items(), key=lambda kv: kv[1][0]["start_utc"]):
        r0 = rows[0]
        cells = {r["line"]: r for r in rows}

        def fmt(line):
            r = cells.get(line)
            if not r or not r.get("cote_min_gsax"):
                return "—"
            return f"{r['cote_min_gsax']:.3f}"

        print(
            f"{r0['start_utc'][:16]:16} {r0['away']+'@'+r0['home']:12} "
            f"{','.join(r0['signals']):10} {fmt(5.5):>7} {fmt(6.5):>7} {fmt(7.5):>7}"
        )
        skip = r0.get("gsax_skip") or ""
        _log(
            f"  gardiens {r0['goalies']} | {r0.get('goalie_note') or 'source ?'}"
            + (f" | {skip}" if skip else "")
            + (f" | {r0['rotowire_note']}" if r0.get("rotowire_note") else "")
        )
        for r in sorted(rows, key=lambda x: x["line"]):
            cg = r.get("cote_min_gsax") or r.get("cote_min")
            pin = r.get("pinnacle")
            pin_txt = f"{pin:.3f}" if pin is not None else "n/a"
            _log(
                f"  U{r['line']} signal={'+'.join(r['signals'])} "
                f"Pmin={r['p_match']:.1%} cote_min={r['cote_min']:.3f}"
                + (f" → {cg:.3f} (+GSAx {r['delta_gsax']:+.1%})" if r.get("delta_gsax") else "")
                + f" | Pinnacle {pin_txt} | {r.get('pinnacle_note') or 'n/a'}"
            )

    append_journal(
        [
            {
                "ID_Match": r["game_id"],
                "Start": r["start_utc"],
                "Home": r["home"],
                "Away": r["away"],
                "Line": r["line"],
                "Signals": "+".join(r["signals"]),
                "P_Match": f"{r['p_match']:.4f}",
                "Cote_Min": f"{r['cote_min']:.3f}" if r["cote_min"] else "",
                "Cote_Min_GSAx": f"{r['cote_min_gsax']:.3f}" if r.get("cote_min_gsax") else "",
                "Goalies": r["goalies"],
                "Note": (
                    (r.get("goalie_note") or "")
                    + (f" | {r['rotowire_note']}" if r.get("rotowire_note") else "")
                    + (
                        f" | Pinnacle {r['pinnacle']:.3f} {r.get('pinnacle_note')}"
                        if r.get("pinnacle") is not None
                        else f" | {r.get('pinnacle_note') or 'Pinnacle n/a'}"
                    )
                ).strip(" |"),
            }
            for r in results
        ]
    )

    if args.report:
        slot = args.slot or ("21" if datetime.now().hour >= 21 else "18")
        _send_report(build_report_message(slot, upcoming, results, finished), args.dry_run, slot)
        return 0

    if TELEGRAM_COTE_MIN:
        for gid, rows in by_game.items():
            key = f"{gid}|script-unders"
            if deja_alerte(key):
                _log(f"Déjà alerté : {key}")
                continue
            msg = format_telegram(rows)
            if args.dry_run:
                _log("DRY-RUN Telegram:\n" + msg)
            else:
                if envoyer_telegram(msg):
                    enregistrer_alerte(key)
                    _log(f"Telegram envoyé : {key}")
                else:
                    _log(f"Telegram non envoyé, nouvel essai plus tard : {key}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
