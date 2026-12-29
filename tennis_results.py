"""
Résultats matchs tennis (ESPN scoreboard public).

Usages :
- Règlement paper O/U / secours ML (tennis_clv)
- Overlay Elo/fatigue quand Sackmann est en retard (tennis_state)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import requests

from tennis_state import infer_surface, normalize_player_name

ESPN_ATP_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"
)


@dataclass(frozen=True)
class CompletedMatchResult:
    player_a: str
    player_b: str
    winner: str
    loser: str
    total_games: int
    sets_a: int
    sets_b: int
    n_sets: int
    start: datetime | None
    event_name: str
    surface: str
    source: str
    note: str = ""
    # walkover / cancelled avant jeu → void paper (pas de W/L)
    void_reason: str = ""

    @property
    def is_void(self) -> bool:
        return bool(self.void_reason)

    @property
    def match_date_int(self) -> int | None:
        if self.start is None:
            return None
        return int(self.start.astimezone(timezone.utc).strftime("%Y%m%d"))

    @property
    def dedupe_key(self) -> tuple[str, str, str]:
        """Clé stable (gagnant, perdant, jour UTC)."""
        w = normalize_player_name(self.winner)
        l = normalize_player_name(self.loser)
        d = (
            self.start.astimezone(timezone.utc).strftime("%Y-%m-%d")
            if self.start
            else "?"
        )
        return (w, l, d)


def _note_is_walkover(note: str, status_name: str = "") -> bool:
    blob = f"{note} {status_name}".lower()
    return any(
        k in blob
        for k in (
            "walkover",
            "walk over",
            "w/o",
            "wo ",
            " status_walkover",
            "withdraw",
            "forfait",
            "cancelled",
            "canceled",
            "abandoned",
        )
    )


@dataclass(frozen=True)
class EspnMatchStatus:
    """État live ESPN (équivalent NHL gameState FUT/PRE/LIVE) pour gel CLV."""

    player_a: str
    player_b: str
    # PRE = pas commencé ; LIVE = en cours ; POST = terminé / annulé
    state: str
    start: datetime | None
    event_name: str
    status_name: str = ""


# États encore « pré-match » → on continue de rafraîchir CoteClose (comme NHL FUT/PRE)
ESPN_ETATS_PRE = frozenset({"PRE", "SCHEDULED", "STATUS_SCHEDULED", "STATUS_DELAYED"})


def _parse_espn_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _name_tokens_match(a: str, b: str) -> bool:
    na, nb = normalize_player_name(a), normalize_player_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if na in nb or nb in na:
        return True
    ta, tb = na.split(), nb.split()
    if len(ta) >= 1 and len(tb) >= 1 and ta[-1] == tb[-1]:
        if ta[0][:1] == tb[0][:1]:
            return True
    return False


def _pair_match(pa: str, pb: str, xa: str, xb: str) -> bool:
    return (
        (_name_tokens_match(pa, xa) and _name_tokens_match(pb, xb))
        or (_name_tokens_match(pa, xb) and _name_tokens_match(pb, xa))
    )


def estimate_minutes(total_games: int, n_sets: int) -> int:
    """Proxy minutes si ESPN ne fournit pas la durée."""
    return int(max(55.0, float(total_games) * 3.7 + 10.0 * max(0, n_sets - 1)))


def _parse_scoreboard(data: dict) -> list[CompletedMatchResult]:
    out: list[CompletedMatchResult] = []
    for event in data.get("events") or []:
        event_name = str(event.get("name") or event.get("shortName") or "")
        surface = infer_surface("", event_name)
        for grouping in event.get("groupings") or []:
            gname = (grouping.get("grouping") or {}).get("displayName") or ""
            if "double" in gname.lower():
                continue
            for comp in grouping.get("competitions") or []:
                st = (comp.get("status") or {}).get("type") or {}
                status_name = str(st.get("name") or "")
                # FINAL + WALKOVER / cancelled (completed ou state=post)
                if not (
                    st.get("completed")
                    or str(st.get("state") or "").lower() == "post"
                    or status_name.upper()
                    in (
                        "STATUS_WALKOVER",
                        "STATUS_CANCELLED",
                        "STATUS_CANCELED",
                        "STATUS_ABANDONED",
                    )
                ):
                    continue
                competitors = comp.get("competitors") or []
                if len(competitors) != 2:
                    continue
                names: list[str] = []
                games: list[int] = []
                set_wins: list[int] = []
                winners: list[bool] = []
                n_sets_max = 0
                for c in competitors:
                    ath = c.get("athlete") or {}
                    nm = ath.get("displayName") or ath.get("fullName") or ""
                    if not nm:
                        continue
                    names.append(nm)
                    ls = c.get("linescores") or []
                    n_sets_max = max(n_sets_max, len(ls))
                    g_tot = 0
                    s_won = 0
                    for row in ls:
                        try:
                            g_tot += int(float(row.get("value") or 0))
                        except (TypeError, ValueError):
                            pass
                        if row.get("winner"):
                            s_won += 1
                    games.append(g_tot)
                    set_wins.append(s_won)
                    winners.append(bool(c.get("winner")))
                if len(names) != 2:
                    continue
                note = ""
                for n in comp.get("notes") or []:
                    if n.get("text"):
                        note = str(n["text"])
                        break
                is_wo = _note_is_walkover(note, status_name)
                total_g = int(games[0] + games[1]) if games else 0
                # Match joué : besoin de jeux. Walkover : OK avec 0 jeu.
                if total_g <= 0 and not is_wo:
                    continue
                if winners[0] and not winners[1]:
                    winner, loser = names[0], names[1]
                elif winners[1] and not winners[0]:
                    winner, loser = names[1], names[0]
                elif set_wins and set_wins[0] >= set_wins[1]:
                    winner, loser = names[0], names[1]
                else:
                    winner, loser = names[1], names[0]
                # Walkover : « X bt Y w/o » → X = winner (info), paris paper VOID
                if is_wo and note and " bt " in note.lower():
                    left = re.sub(
                        r"^\(\d+\)\s*", "", note.split(" bt ")[0]
                    ).strip()
                    for nm in names:
                        if _name_tokens_match(left, nm):
                            winner = nm
                            loser = names[1] if nm == names[0] else names[0]
                            break
                out.append(
                    CompletedMatchResult(
                        player_a=names[0],
                        player_b=names[1],
                        winner=winner,
                        loser=loser,
                        total_games=total_g,
                        sets_a=int(set_wins[0]) if set_wins else 0,
                        sets_b=int(set_wins[1]) if set_wins else 0,
                        n_sets=int(n_sets_max),
                        start=_parse_espn_dt(comp.get("startDate") or comp.get("date")),
                        event_name=event_name,
                        surface=surface,
                        source="espn",
                        note=note or status_name,
                        void_reason="walkover" if is_wo else "",
                    )
                )
    return out


def _espn_state_bucket(st: dict) -> str:
    """Mappe status ESPN → PRE | LIVE | POST."""
    state = str(st.get("state") or "").strip().lower()
    name = str(st.get("name") or "").strip().upper()
    if state == "pre" or name in (
        "STATUS_SCHEDULED",
        "STATUS_DELAYED",
        "STATUS_POSTPONED",
    ):
        # postponed : on fige quand même (plus de marché Pncl fiable) → POST
        if name == "STATUS_POSTPONED":
            return "POST"
        return "PRE"
    if state == "in" or name in (
        "STATUS_IN_PROGRESS",
        "STATUS_HALFTIME",
        "STATUS_END_PERIOD",
    ):
        return "LIVE"
    if state == "post" or st.get("completed") or name in (
        "STATUS_FINAL",
        "STATUS_FULL_TIME",
        "STATUS_RETIRED",
        "STATUS_WALKOVER",
        "STATUS_CANCELLED",
        "STATUS_CANCELED",
        "STATUS_ABANDONED",
    ):
        return "POST"
    if name.startswith("STATUS_") and "SCHEDULE" in name:
        return "PRE"
    return "POST" if st.get("completed") else "PRE"


def _parse_scoreboard_statuses(data: dict) -> list[EspnMatchStatus]:
    """Tous les singles du scoreboard avec état PRE/LIVE/POST (gel CLV)."""
    out: list[EspnMatchStatus] = []
    for event in data.get("events") or []:
        event_name = str(event.get("name") or event.get("shortName") or "")
        for grouping in event.get("groupings") or []:
            gname = (grouping.get("grouping") or {}).get("displayName") or ""
            if "double" in gname.lower():
                continue
            for comp in grouping.get("competitions") or []:
                st = (comp.get("status") or {}).get("type") or {}
                competitors = comp.get("competitors") or []
                if len(competitors) != 2:
                    continue
                names: list[str] = []
                for c in competitors:
                    ath = c.get("athlete") or {}
                    nm = ath.get("displayName") or ath.get("fullName") or ""
                    if nm:
                        names.append(nm)
                if len(names) != 2:
                    continue
                out.append(
                    EspnMatchStatus(
                        player_a=names[0],
                        player_b=names[1],
                        state=_espn_state_bucket(st),
                        start=_parse_espn_dt(
                            comp.get("startDate") or comp.get("date")
                        ),
                        event_name=event_name,
                        status_name=str(st.get("name") or st.get("state") or ""),
                    )
                )
    return out


def fetch_espn_atp_completed(
    *,
    dates: str | None = None,
    timeout: float = 30.0,
) -> list[CompletedMatchResult]:
    """
    Matchs singles FINAL du scoreboard ATP ESPN.

    dates: YYYYMMDD optionnel (scoreboard historique du jour).
    """
    params = {}
    if dates:
        params["dates"] = dates
    try:
        r = requests.get(ESPN_ATP_SCOREBOARD, params=params or None, timeout=timeout)
        if r.status_code != 200:
            return []
        return _parse_scoreboard(r.json() or {})
    except Exception:
        return []


def fetch_espn_atp_statuses(
    *,
    dates: str | None = None,
    timeout: float = 30.0,
) -> list[EspnMatchStatus]:
    """Scoreboard ATP courant (PRE/LIVE/POST) — gel CLV façon NHL gameState."""
    params = {}
    if dates:
        params["dates"] = dates
    try:
        r = requests.get(ESPN_ATP_SCOREBOARD, params=params or None, timeout=timeout)
        if r.status_code != 200:
            return []
        return _parse_scoreboard_statuses(r.json() or {})
    except Exception:
        return []


def find_espn_status(
    player_a: str,
    player_b: str,
    *,
    commence: datetime | None = None,
    catalog: list[EspnMatchStatus] | None = None,
    max_hours_delta: float = 36.0,
) -> EspnMatchStatus | None:
    """Retrouve l'état ESPN d'un match (pré / live / fini)."""
    catalog = catalog if catalog is not None else fetch_espn_atp_statuses()
    hits: list[EspnMatchStatus] = []
    for m in catalog:
        if not _pair_match(player_a, player_b, m.player_a, m.player_b):
            continue
        if commence is not None and m.start is not None:
            ca = commence if commence.tzinfo else commence.replace(tzinfo=timezone.utc)
            ms = m.start if m.start.tzinfo else m.start.replace(tzinfo=timezone.utc)
            if abs((ms - ca).total_seconds()) > max_hours_delta * 3600:
                continue
        hits.append(m)
    if not hits:
        for m in catalog:
            if _pair_match(player_a, player_b, m.player_a, m.player_b):
                hits.append(m)
    if not hits:
        return None
    if commence is not None:

        def _key(m: EspnMatchStatus) -> float:
            if m.start is None:
                return 1e18
            ca = commence if commence.tzinfo else commence.replace(tzinfo=timezone.utc)
            ms = m.start if m.start.tzinfo else m.start.replace(tzinfo=timezone.utc)
            return abs((ms - ca).total_seconds())

        hits.sort(key=_key)
    return hits[0]


def fetch_espn_completed_range(
    start: date,
    end: date | None = None,
    *,
    step_days: int = 5,
    timeout: float = 30.0,
) -> list[CompletedMatchResult]:
    """
    Backfill ESPN par échantillonnage de dates (le scoreboard renvoie
    le tournoi entier actif ce jour-là).
    """
    end = end or datetime.now(timezone.utc).date()
    if start > end:
        start, end = end, start
    step = max(1, int(step_days))
    keys: set[tuple[str, str, str]] = set()
    out: list[CompletedMatchResult] = []
    cur = start
    date_keys: list[str] = []
    while cur <= end:
        date_keys.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=step)
    # Toujours inclure aujourd'hui
    today_k = end.strftime("%Y%m%d")
    if today_k not in date_keys:
        date_keys.append(today_k)
    # Sans dates = live courant
    for dk in [None, *date_keys]:
        batch = fetch_espn_atp_completed(dates=dk, timeout=timeout)
        for m in batch:
            k = m.dedupe_key
            if k in keys:
                continue
            keys.add(k)
            out.append(m)
    out.sort(key=lambda m: m.start or datetime.min.replace(tzinfo=timezone.utc))
    return out


def find_espn_match(
    player_a: str,
    player_b: str,
    *,
    commence: datetime | None = None,
    catalog: list[CompletedMatchResult] | None = None,
    max_hours_delta: float = 36.0,
) -> CompletedMatchResult | None:
    """Retrouve un match FINAL ESPN pour la paire de joueurs."""
    catalog = catalog if catalog is not None else fetch_espn_atp_completed()
    hits: list[CompletedMatchResult] = []
    for m in catalog:
        if not _pair_match(player_a, player_b, m.player_a, m.player_b):
            continue
        if commence is not None and m.start is not None:
            ca = commence if commence.tzinfo else commence.replace(tzinfo=timezone.utc)
            ms = m.start if m.start.tzinfo else m.start.replace(tzinfo=timezone.utc)
            if abs((ms - ca).total_seconds()) > max_hours_delta * 3600:
                continue
        hits.append(m)
    if not hits:
        for m in catalog:
            if _pair_match(player_a, player_b, m.player_a, m.player_b):
                hits.append(m)
    if not hits:
        return None
    if commence is not None:

        def _key(m: CompletedMatchResult) -> float:
            if m.start is None:
                return 1e18
            ca = commence if commence.tzinfo else commence.replace(tzinfo=timezone.utc)
            ms = m.start if m.start.tzinfo else m.start.replace(tzinfo=timezone.utc)
            return abs((ms - ca).total_seconds())

        hits.sort(key=_key)
    return hits[0]


_OU_RE = re.compile(r"^OU_(over|under)_(\d+(?:\.\d+)?)$", re.I)


def parse_ou_marche(marche: str) -> tuple[str, float] | None:
    m = _OU_RE.match((marche or "").strip())
    if not m:
        return None
    return m.group(1).lower(), float(m.group(2))


def ou_won(total_games: int, line: float, side: str) -> bool | None:
    """True/False = W/L ; None = push (ligne entière exacte)."""
    side = side.lower()
    if abs(float(total_games) - float(line)) < 1e-9:
        return None
    went_over = float(total_games) > float(line)
    if side == "over":
        return went_over
    if side == "under":
        return not went_over
    return None
