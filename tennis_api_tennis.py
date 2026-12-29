"""
Client API-Tennis (api-tennis.com) — fixtures + stats service.

Usage :
  - Overlay ServeStatsBook quand Sackmann est en retard
  - Clé : API_TENNIS_KEY (env/tennis.env ou common.env)

Doc : https://api-tennis.com/documentation
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import requests

from tennis_data import MatchServeStats
from tennis_state import infer_surface, normalize_player_name

API_BASE = "https://api.api-tennis.com/tennis/"
# Doc get_events : Atp Singles = 265
ATP_SINGLES_EVENT_TYPE = "265"


def api_tennis_key() -> str:
    return (
        os.environ.get("API_TENNIS_KEY", "").strip()
        or os.environ.get("TENNIS_API_TENNIS_KEY", "").strip()
    )


@dataclass(frozen=True)
class ApiTennisMatch:
    event_key: str
    winner: str
    loser: str
    player1: str
    player2: str
    first_player_key: str
    second_player_key: str
    winner_is_first: bool
    event_date: date | None
    tournament: str
    surface: str
    serve: MatchServeStats | None
    source: str = "api_tennis"

    @property
    def dedupe_key(self) -> tuple[str, str, str]:
        d = self.event_date.isoformat() if self.event_date else "?"
        return (
            normalize_player_name(self.winner),
            normalize_player_name(self.loser),
            d,
        )


def _norm_stat(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _stat_index(statistics: list) -> dict[str, dict[str, dict]]:
    """
    index[player_key][norm_stat_name] = {won, total, value}
    """
    out: dict[str, dict[str, dict]] = {}
    for row in statistics or []:
        if not isinstance(row, dict):
            continue
        pk = str(row.get("player_key") or "")
        sn = _norm_stat(str(row.get("stat_name") or ""))
        if not pk or not sn:
            continue
        won = row.get("stat_won")
        total = row.get("stat_total")
        try:
            won_i = int(float(won)) if won is not None and won != "" else None
        except (TypeError, ValueError):
            won_i = None
        try:
            tot_i = int(float(total)) if total is not None and total != "" else None
        except (TypeError, ValueError):
            tot_i = None
        out.setdefault(pk, {})[sn] = {
            "won": won_i,
            "total": tot_i,
            "value": row.get("stat_value"),
            "raw": sn,
        }
    return out


def _pick_stat(bag: dict[str, dict], *candidates: str) -> dict | None:
    for cand in candidates:
        c = _norm_stat(cand)
        if c in bag:
            return bag[c]
        for k, v in bag.items():
            if c in k or k in c:
                return v
    return None


def _serve_side_from_stats(bag: dict[str, dict]) -> tuple[int, int, int | None, int | None, int | None] | None:
    """
    Retourne (svpt, serve_won, 1st_in, 1st_won, 2nd_won) ou None.
    """
    s1p = _pick_stat(
        bag,
        "1st serve points won",
        "first serve points won",
        "1st serve won",
    )
    s2p = _pick_stat(
        bag,
        "2nd serve points won",
        "second serve points won",
        "2nd serve won",
    )
    s1in = _pick_stat(
        bag,
        "1st serve",
        "first serve",
        "1st serves in",
        "first serves in",
    )
    spw = _pick_stat(
        bag,
        "service points won",
        "serve points won",
        "points won on serve",
    )

    first_won = s1p.get("won") if s1p else None
    first_att = s1p.get("total") if s1p else None  # points joués derrière 1er
    second_won = s2p.get("won") if s2p else None
    second_att = s2p.get("total") if s2p else None

    # "1st serve" : souvent won=in, total=attempts (= svpt)
    first_in = s1in.get("won") if s1in else None
    svpt_from_1st = s1in.get("total") if s1in else None

    if first_in is None and first_att is not None:
        # approx : 1stIn ≈ points sur 1er service
        first_in = first_att

    if first_won is not None and second_won is not None:
        serve_won = int(first_won) + int(second_won)
        if svpt_from_1st is not None:
            svpt = int(svpt_from_1st)
        elif first_att is not None and second_att is not None:
            svpt = int(first_att) + int(second_att)
        elif spw and spw.get("total") is not None:
            svpt = int(spw["total"])
            if spw.get("won") is not None:
                serve_won = int(spw["won"])
        else:
            return None
        if first_in is None and first_att is not None:
            first_in = int(first_att)
        return (
            svpt,
            serve_won,
            int(first_in) if first_in is not None else None,
            int(first_won),
            int(second_won),
        )

    if spw and spw.get("won") is not None and spw.get("total") is not None:
        return int(spw["total"]), int(spw["won"]), None, None, None
    return None


def stats_to_serve(
    statistics: list,
    *,
    first_player_key: str,
    second_player_key: str,
    winner_is_first: bool,
) -> MatchServeStats | None:
    idx = _stat_index(statistics)
    b1 = idx.get(str(first_player_key), {})
    b2 = idx.get(str(second_player_key), {})
    if not b1 or not b2:
        return None
    side1 = _serve_side_from_stats(b1)
    side2 = _serve_side_from_stats(b2)
    if side1 is None or side2 is None:
        return None
    if winner_is_first:
        w, l = side1, side2
    else:
        w, l = side2, side1
    serve = MatchServeStats(
        w_svpt=w[0],
        w_serve_won=w[1],
        l_svpt=l[0],
        l_serve_won=l[1],
        w_1st_in=w[2],
        w_1st_won=w[3],
        w_2nd_won=w[4],
        l_1st_in=l[2],
        l_1st_won=l[3],
        l_2nd_won=l[4],
    )
    return serve if serve.valid else None


def _api_get(method: str, **params) -> list | dict | None:
    key = api_tennis_key()
    if not key:
        return None
    q = {"method": method, "APIkey": key, **params}
    try:
        r = requests.get(API_BASE, params=q, timeout=45)
        if r.status_code != 200:
            return None
        data = r.json()
    except Exception:
        return None
    if not data or not data.get("success"):
        return None
    return data.get("result")


def fetch_fixtures(
    date_start: date | str,
    date_stop: date | str | None = None,
    *,
    event_type_key: str = ATP_SINGLES_EVENT_TYPE,
) -> list[dict]:
    ds = date_start if isinstance(date_start, str) else date_start.isoformat()
    de = date_stop if date_stop is not None else date_start
    de_s = de if isinstance(de, str) else de.isoformat()
    result = _api_get(
        "get_fixtures",
        date_start=ds,
        date_stop=de_s,
        event_type_key=event_type_key,
    )
    if not isinstance(result, list):
        return []
    return [x for x in result if isinstance(x, dict)]


def fetch_odds_raw(
    date_start: date | str,
    date_stop: date | str | None = None,
    *,
    event_type_key: str = ATP_SINGLES_EVENT_TYPE,
) -> dict[str, dict]:
    """
    get_odds → {event_key_str: {market_name: ...}}.
    Couvre Pncl Home/Away + Over/Under by Games in Match.
    """
    ds = date_start if isinstance(date_start, str) else date_start.isoformat()
    de = date_stop if date_stop is not None else date_start
    de_s = de if isinstance(de, str) else de.isoformat()
    result = _api_get(
        "get_odds",
        date_start=ds,
        date_stop=de_s,
        event_type_key=event_type_key,
    )
    if not isinstance(result, dict):
        return {}
    out: dict[str, dict] = {}
    for ek, markets in result.items():
        if isinstance(markets, dict):
            out[str(ek)] = markets
    return out


def _pncl_price(books: object) -> float | None:
    if not isinstance(books, dict):
        return None
    for key in ("Pncl", "Pinnacle", "pinnacle", "PINNACLE"):
        raw = books.get(key)
        if raw is None or raw == "":
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if v > 1.01:
            return v
    return None


def _parse_h2h_pncl(market: object) -> tuple[float, float] | None:
    """Home/Away Pncl → (cote_home, cote_away)."""
    if not isinstance(market, dict):
        return None
    home = away = None
    for side_key, books in market.items():
        sk = str(side_key).strip().lower()
        price = _pncl_price(books)
        if price is None:
            continue
        if sk in ("home", "1", "player 1"):
            home = price
        elif sk in ("away", "2", "player 2"):
            away = price
    if home is None or away is None:
        return None
    return home, away


def _parse_ou_games_pncl(market: object) -> dict[float, dict[str, float]]:
    """
    Over/Under by Games in Match → {line: {over, under}} (Pncl only).
    Ignore les lignes entières sans .5 si under/over manquant.
    """
    if not isinstance(market, dict):
        return {}
    overs: dict[float, float] = {}
    unders: dict[float, float] = {}
    for side_key, lines in market.items():
        if not isinstance(lines, dict):
            continue
        sk = str(side_key).strip().lower()
        # Clés API : "... Over" / "... Under" (pas le marché sets Over/Under 2.5)
        if sk.endswith("under"):
            bucket = unders
        elif sk.endswith("over"):
            bucket = overs
        else:
            continue
        for line_s, books in lines.items():
            try:
                line = round(float(line_s), 1)
            except (TypeError, ValueError):
                continue
            # Totaux match jeux typiques 15–45 ; évite 2.5 (sets)
            if line < 12.0 or line > 55.0:
                continue
            price = _pncl_price(books)
            if price is None:
                continue
            bucket[line] = price
    out: dict[float, dict[str, float]] = {}
    for line in set(overs) & set(unders):
        out[line] = {"over": overs[line], "under": unders[line]}
    return out


def _fixture_commence_iso(row: dict, *, tz_name: str = "Europe/Paris") -> str | None:
    """event_date + event_time → ISO UTC (tz tournoi, défaut Europe/Paris)."""
    d = str(row.get("event_date") or "").strip()[:10]
    t = str(row.get("event_time") or "").strip()
    if not d or not t:
        return None
    if len(t) == 5:
        t = f"{t}:00"
    try:
        from zoneinfo import ZoneInfo

        local = datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=ZoneInfo(tz_name)
        )
        return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        try:
            naive = datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M:%S")
            return naive.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            return None


def _fixture_is_upcoming(row: dict) -> bool:
    final = str(row.get("event_final_result") or "").strip()
    if final not in ("", "-"):
        return False
    status = str(row.get("event_status") or "").lower()
    if status in (
        "finished",
        "retired",
        "ended",
        "complete",
        "completed",
        "walkover",
        "cancelled",
        "canceled",
        "postponed",
    ):
        return False
    if str(row.get("event_live") or "") == "1" and status not in ("", "1", "0", "not started"):
        # live en cours — sniper pré-match only
        if status not in ("not started", "ns"):
            return False
    et = str(row.get("event_type_type") or "").lower()
    if "double" in et:
        return False
    return True


def fixture_to_odds_event(
    row: dict,
    markets: dict,
    *,
    bookmaker_key: str = "pinnacle",
    tz_name: str = "Europe/Paris",
) -> dict | None:
    """
    Convertit fixture + get_odds en event shape Odds API
    (home_team / away_team / bookmakers[pinnacle].markets h2h+totals).
    """
    if not _fixture_is_upcoming(row):
        return None
    p1 = str(row.get("event_first_player") or "").strip()
    p2 = str(row.get("event_second_player") or "").strip()
    if not p1 or not p2:
        return None
    h2h = _parse_h2h_pncl(markets.get("Home/Away"))
    if h2h is None:
        return None
    cote_h, cote_a = h2h
    totals = _parse_ou_games_pncl(markets.get("Over/Under by Games in Match"))
    commence = _fixture_commence_iso(row, tz_name=tz_name)
    ek = str(row.get("event_key") or "")
    if not ek:
        return None

    markets_out: list[dict] = [
        {
            "key": "h2h",
            "outcomes": [
                {"name": p1, "price": cote_h},
                {"name": p2, "price": cote_a},
            ],
        }
    ]
    if totals:
        outcomes = []
        for line, sides in sorted(totals.items()):
            outcomes.append(
                {"name": "Over", "price": sides["over"], "point": line}
            )
            outcomes.append(
                {"name": "Under", "price": sides["under"], "point": line}
            )
        markets_out.append({"key": "totals", "outcomes": outcomes})

    return {
        "id": f"apitennis_{ek}",
        "sport_key": "api_tennis_atp",
        "sport_title": str(row.get("tournament_name") or "ATP"),
        "commence_time": commence,
        "home_team": p1,
        "away_team": p2,
        "bookmakers": [{"key": bookmaker_key, "markets": markets_out}],
        "_api_tennis": {
            "event_key": ek,
            "tournament": str(row.get("tournament_name") or ""),
            "round": str(row.get("tournament_round") or ""),
        },
    }


def fetch_upcoming_odds_events(
    *,
    days_ahead: int = 2,
    bookmaker_key: str = "pinnacle",
    tz_name: str = "Europe/Paris",
    event_type_key: str = ATP_SINGLES_EVENT_TYPE,
) -> list[dict]:
    """
    Fixtures ATP Singles à venir + cotes Pncl (ML + O/U jeux si dispo).
    Shape compatible tennis_sniper._parse_book_markets.
    """
    today = datetime.now(timezone.utc).date()
    stop = today + timedelta(days=max(0, int(days_ahead)))
    fixtures = fetch_fixtures(today, stop, event_type_key=event_type_key)
    odds_map = fetch_odds_raw(today, stop, event_type_key=event_type_key)
    out: list[dict] = []
    for row in fixtures:
        ek = str(row.get("event_key") or "")
        markets = odds_map.get(ek)
        if not markets:
            continue
        ev = fixture_to_odds_event(
            row, markets, bookmaker_key=bookmaker_key, tz_name=tz_name
        )
        if ev is not None:
            out.append(ev)
    return out


def _winner_is_first(row: dict) -> bool | None:
    w = str(row.get("event_winner") or "").strip().lower()
    if w in ("first player", "first", "1"):
        return True
    if w in ("second player", "second", "2"):
        return False
    # fallback score sets
    final = str(row.get("event_final_result") or "")
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", final)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            return True
        if b > a:
            return False
    return None


def parse_fixture(row: dict) -> ApiTennisMatch | None:
    final = str(row.get("event_final_result") or "").strip()
    if final in ("", "-"):
        return None
    status = str(row.get("event_status") or "").lower()
    if row.get("event_live") == "1" and status not in (
        "finished",
        "retired",
        "ended",
        "complete",
        "completed",
    ):
        return None

    p1 = str(row.get("event_first_player") or "").strip()
    p2 = str(row.get("event_second_player") or "").strip()
    if not p1 or not p2:
        return None
    wif = _winner_is_first(row)
    if wif is None:
        return None
    winner, loser = (p1, p2) if wif else (p2, p1)
    pk1 = str(row.get("first_player_key") or "")
    pk2 = str(row.get("second_player_key") or "")
    tourney = str(row.get("tournament_name") or "")
    surface = infer_surface("", tourney)
    serve = stats_to_serve(
        row.get("statistics") or [],
        first_player_key=pk1,
        second_player_key=pk2,
        winner_is_first=wif,
    )
    return ApiTennisMatch(
        event_key=str(row.get("event_key") or ""),
        winner=winner,
        loser=loser,
        player1=p1,
        player2=p2,
        first_player_key=pk1,
        second_player_key=pk2,
        winner_is_first=wif,
        event_date=_parse_date(row.get("event_date")),
        tournament=tourney,
        surface=surface,
        serve=serve,
    )


def fetch_finished_with_serve(
    start: date,
    end: date | None = None,
    *,
    chunk_days: int = 3,
) -> list[ApiTennisMatch]:
    """Backfill ATP Singles finished ; garde ceux avec stats service parseables."""
    end = end or datetime.now(timezone.utc).date()
    if start > end:
        start, end = end, start
    chunk = max(1, int(chunk_days))
    seen: set[tuple[str, str, str]] = set()
    out: list[ApiTennisMatch] = []
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=chunk - 1), end)
        for row in fetch_fixtures(cur, stop):
            et = str(row.get("event_type_type") or "").lower()
            if "double" in et:
                continue
            m = parse_fixture(row)
            if m is None or m.serve is None:
                continue
            if m.dedupe_key in seen:
                continue
            seen.add(m.dedupe_key)
            out.append(m)
        cur = stop + timedelta(days=1)
    out.sort(key=lambda m: m.event_date or date.min)
    return out


def probe_api() -> dict:
    """Santé + échantillon stats (pour smoke test)."""
    key = api_tennis_key()
    if not key:
        return {"ok": False, "error": "API_TENNIS_KEY manquante"}
    today = datetime.now(timezone.utc).date()
    rows = fetch_fixtures(today - timedelta(days=2), today)
    with_stats = [r for r in rows if r.get("statistics")]
    parsed = []
    for r in rows:
        m = parse_fixture(r)
        if m and m.serve:
            parsed.append(m)
    sample_names = []
    if with_stats:
        idx = _stat_index(with_stats[0].get("statistics") or [])
        for pk, bag in idx.items():
            sample_names.extend(list(bag.keys())[:12])
            break
    return {
        "ok": True,
        "fixtures": len(rows),
        "with_statistics_field": len(with_stats),
        "parsed_serve": len(parsed),
        "sample_stat_names": sorted(set(sample_names))[:20],
        "sample_match": (
            f"{parsed[0].winner} def {parsed[0].loser} "
            f"svpt={parsed[0].serve.w_svpt}/{parsed[0].serve.l_svpt}"
            if parsed
            else None
        ),
    }
