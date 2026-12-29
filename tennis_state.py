"""
État live tennis : Elo + stats service PIT + index noms + calib sets/O/U.

Construit depuis les CSV Sackmann, cache disque optionnel pour démarrage rapide.
"""
from __future__ import annotations

import pickle
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from tennis_calib import (
    CalibSample,
    SetsCalibrator,
    SetsSample,
    TbCalibrator,
    TbSample,
    TotalsCalibrator,
    apply_sets_calibrator,
    tb_raw_p_fav_wins,
)
from tennis_data import load_atp_matches, maybe_refresh_sackmann, years_from_env
from tennis_model import project_matchup
from tennis_params import (
    TENNIS_API_TENNIS_BACKFILL_DAYS,
    TENNIS_API_TENNIS_CHUNK_DAYS,
    TENNIS_API_TENNIS_SERVE,
    TENNIS_ESPN_BACKFILL_DAYS,
    TENNIS_ESPN_OVERLAY,
    TENNIS_ESPN_STEP_DAYS,
    TENNIS_SERVE_SOURCE,
    TENNIS_SETS_CALIB,
    TENNIS_SETS_CALIB_MIN_SAMPLES,
    TENNIS_SETS_COND_SHIFT,
    TENNIS_TB_CALIB,
    TENNIS_TB_CALIB_MIN_SAMPLES,
    TENNIS_TOTALS_CALIB,
    TENNIS_TOTALS_CALIB_BANDS,
    TENNIS_TOTALS_CALIB_MIN_SAMPLES,
    TENNIS_TOTAL_GAMES_LINES,
)
from tennis_ratings import FatigueBook, SurfaceEloBook
from tennis_serve import ServeStatsBook

_ROOT = Path(__file__).resolve().parent
_DEFAULT_CACHE = _ROOT / "data" / "tennis" / "state_cache.pkl"
# v8 : overlay ESPN (Elo/fatigue) quand Sackmann lag
_STATE_VERSION = 8


def normalize_player_name(name: str) -> str:
    """Normalise un nom Odds API / Sackmann pour matching."""
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace(".", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clamp_serve(p: float) -> float:
    return max(0.50, min(0.85, float(p)))


@dataclass
class TennisLiveState:
    elo: SurfaceEloBook = field(default_factory=SurfaceEloBook)
    serve: ServeStatsBook = field(default_factory=ServeStatsBook)
    fatigue: FatigueBook = field(default_factory=FatigueBook)
    name_to_id: dict[str, str] = field(default_factory=dict)
    id_to_name: dict[str, str] = field(default_factory=dict)
    totals_calib: TotalsCalibrator | None = None
    sets_calib: SetsCalibrator | None = None
    tb_calib: TbCalibrator | None = None
    n_matches: int = 0
    n_espn_overlay: int = 0
    n_api_tennis_serve: int = 0
    built_at: float = 0.0
    version: int = _STATE_VERSION
    # Clés ESPN déjà appliquées (évite double-maj sur cache)
    espn_keys: set = field(default_factory=set)
    api_tennis_serve_keys: set = field(default_factory=set)

    def register_name(self, player_id: str, name: str) -> None:
        if not player_id or not name:
            return
        # Ne pas écraser un id Sackmann par un alias synthétique espn:/apit:
        key = normalize_player_name(name)
        if key:
            prev = self.name_to_id.get(key)
            synthetic = str(player_id).startswith(("apit:", "espn:"))
            if prev and synthetic and not str(prev).startswith(("apit:", "espn:")):
                pass  # garde l'id réel
            else:
                self.name_to_id[key] = player_id
        if not str(player_id).startswith(("apit:", "espn:")):
            self.id_to_name[player_id] = name
        elif player_id not in self.id_to_name:
            self.id_to_name[player_id] = name

    @staticmethod
    def _is_synthetic_id(player_id: str) -> bool:
        return str(player_id).startswith(("apit:", "espn:"))

    def _resolve_by_initials(self, key: str) -> str | None:
        """
        API-Tennis / books : « T. Griekspoor » → Tallon Griekspoor,
        « J. M. Cerundolo » → Juan Manuel Cerundolo, « S. Tsitsipas » → Stefanos.
        Préfère les ids Sackmann aux ids synthétiques apit:/espn:.
        """
        parts = key.split()
        if len(parts) < 2:
            return None
        last = parts[-1]
        initials = parts[:-1]
        # Initiales type « t », « j m », « jm » (1–2 lettres) — pas un prénom complet
        if not all(1 <= len(tok) <= 2 for tok in initials):
            return None

        matches: list[str] = []
        for nn, pid in self.name_to_id.items():
            np = nn.split()
            if len(np) < 2 or np[-1] != last:
                continue
            given = np[:-1]
            # Ignorer les entrées déjà abrégées (« t griekspoor ») comme cible
            if all(len(g) <= 2 for g in given):
                continue
            ok = False
            if len(initials) == 1:
                init = initials[0]
                if len(init) == 1:
                    ok = given[0].startswith(init)
                else:
                    # « jm » → juan manuel (concat premières lettres)
                    joined = "".join(g[0] for g in given if g)
                    ok = joined.startswith(init) or (
                        len(given) >= 1 and given[0].startswith(init)
                    )
            else:
                if len(given) < len(initials):
                    continue
                ok = all(
                    given[i].startswith(initials[i]) for i in range(len(initials))
                )
            if ok:
                matches.append(pid)

        if not matches:
            return None
        real = [p for p in matches if not self._is_synthetic_id(p)]
        pool = set(real) if real else set(matches)
        if len(pool) == 1:
            return next(iter(pool))
        return None

    def resolve_player(self, name: str) -> str | None:
        key = normalize_player_name(name)
        if not key:
            return None

        # Toujours tenter le matching initiale+nom : peut upgrader apit: → Sackmann
        by_init = self._resolve_by_initials(key)

        if key in self.name_to_id:
            pid = self.name_to_id[key]
            if by_init and self._is_synthetic_id(pid) and not self._is_synthetic_id(by_init):
                self.name_to_id[key] = by_init
                return by_init
            if not self._is_synthetic_id(pid):
                return pid
            if by_init:
                self.name_to_id[key] = by_init
                return by_init
            return pid

        if by_init:
            self.name_to_id[key] = by_init  # alias abrégé pour les prochains scans
            return by_init

        parts = key.split()
        if not parts:
            return None
        last = parts[-1]
        cands = {
            pid
            for nn, pid in self.name_to_id.items()
            if nn.split()[-1] == last and not self._is_synthetic_id(pid)
        }
        if len(cands) == 1:
            pid = next(iter(cands))
            self.name_to_id[key] = pid
            return pid
        cands2 = {
            pid
            for nn, pid in self.name_to_id.items()
            if all(tok in nn.split() for tok in parts) and not self._is_synthetic_id(pid)
        }
        if len(cands2) == 1:
            pid = next(iter(cands2))
            self.name_to_id[key] = pid
            return pid
        return None

    def project_match(
        self,
        id_a: str,
        id_b: str,
        surface: str,
        *,
        best_of: int = 3,
        match_date: int | str | None = None,
    ):
        """Projection complète : fatigue → moteur → sets-calib → (O/U côté sniper)."""
        from datetime import datetime, timezone

        ea, eb = self.elo.matchup_elos(id_a, id_b, surface)
        rel = self.elo.matchup_reliability(id_a, id_b, surface)
        p_sa = p_sb = None
        if TENNIS_SERVE_SOURCE == "stats":
            p_sa, p_sb = self.serve.matchup_serve_probs_engine(
                id_a, id_b, surface, ea, eb
            )
        md = match_date
        if md is None:
            md = int(datetime.now(timezone.utc).strftime("%Y%m%d"))
        pen_a, pen_b = self.fatigue.matchup_penalties(id_a, id_b, md)
        if p_sa is not None and p_sb is not None:
            p_sa = _clamp_serve(p_sa - pen_a)
            p_sb = _clamp_serve(p_sb - pen_b)
        pred = project_matchup(
            ea,
            eb,
            surface,
            best_of=best_of,
            p_serve_a=p_sa,
            p_serve_b=p_sb,
            tb_calibrator=self.tb_calib,
            reliability=rel,
        )
        p_fav = max(pred.p_a_win, pred.p_b_win)
        return apply_sets_calibrator(pred, self.sets_calib, p_fav), p_fav


def build_live_state(years: list[int] | None = None) -> TennisLiveState:
    """Rejoue l'historique (PIT) : Elo + serve + fit calib TB/sets/O/U."""
    matches = load_atp_matches(years or years_from_env(), download_missing=True)
    state = TennisLiveState()
    method_ou = TENNIS_TOTALS_CALIB.strip().lower()
    method_sets = TENNIS_SETS_CALIB.strip().lower()
    method_tb = TENNIS_TB_CALIB.strip().lower()
    collect = method_ou not in ("none", "off", "0", "false") or method_sets not in (
        "none",
        "off",
        "0",
        "false",
    )
    need_tb = method_tb not in ("none", "off", "0", "false")
    snaps: list[tuple] = []
    tb_samples: list[TbSample] = []
    lines = TENNIS_TOTAL_GAMES_LINES

    for m in matches:
        if m.score.walkover:
            continue
        state.register_name(m.winner_id, m.winner_name)
        state.register_name(m.loser_id, m.loser_name)

        if need_tb and not m.score.retired and m.score.tiebreak_winner_won:
            ea, eb = state.elo.matchup_elos(m.winner_id, m.loser_id, m.surface)
            if TENNIS_SERVE_SOURCE == "stats":
                pa, pb = state.serve.matchup_serve_probs_engine(
                    m.winner_id, m.loser_id, m.surface, ea, eb
                )
            else:
                from tennis_model import elo_to_serve_probs
                from tennis_params import (
                    TENNIS_ELO_POINT_SCALE,
                    TENNIS_POINT_SENSITIVITY,
                    mu_serve_for_surface,
                )

                pa, pb = elo_to_serve_probs(
                    ea,
                    eb,
                    mu_serve=mu_serve_for_surface(m.surface),
                    elo_point_scale=TENNIS_ELO_POINT_SCALE,
                    point_sensitivity=TENNIS_POINT_SENSITIVITY,
                )
            fav_is_w = ea >= eb
            p_raw = tb_raw_p_fav_wins(
                pa, pb, surface=m.surface, fav_is_winner=fav_is_w
            )
            for w_won_tb in m.score.tiebreak_winner_won:
                y = 1.0 if (bool(w_won_tb) == fav_is_w) else 0.0
                tb_samples.append(TbSample(p_raw=float(p_raw), y=y))

        if (
            collect
            and m.best_of == 3
            and m.score.usable_for_totals
            and m.score.total_games is not None
        ):
            ea, eb = state.elo.matchup_elos(m.winner_id, m.loser_id, m.surface)
            rel = state.elo.matchup_reliability(
                m.winner_id, m.loser_id, m.surface
            )
            p_sa = p_sb = None
            if TENNIS_SERVE_SOURCE == "stats":
                p_sa, p_sb = state.serve.matchup_serve_probs_engine(
                    m.winner_id, m.loser_id, m.surface, ea, eb
                )
            pen_a, pen_b = state.fatigue.matchup_penalties(
                m.winner_id, m.loser_id, m.tourney_date
            )
            if p_sa is not None and p_sb is not None:
                p_sa = _clamp_serve(p_sa - pen_a)
                p_sb = _clamp_serve(p_sb - pen_b)
            pred = project_matchup(
                ea,
                eb,
                m.surface,
                best_of=m.best_of,
                p_serve_a=p_sa,
                p_serve_b=p_sb,
                reliability=rel,
            )
            p_fav = max(pred.p_a_win, pred.p_b_win)
            snaps.append((pred, int(m.score.total_games), len(m.score.sets), p_fav))

        state.elo.update_after_match(m.winner_id, m.loser_id, m.surface)
        if m.serve is not None and m.serve.valid:
            state.serve.update_after_match(m)
        if not m.score.retired and not m.score.walkover:
            state.fatigue.update_after_match(
                m.winner_id, m.loser_id, m.tourney_date, m.minutes
            )
        state.n_matches += 1

    # Sackmann souvent en retard → Elo/fatigue ESPN + serve API-Tennis
    apply_espn_overlay(state, sackmann_matches=matches)
    apply_api_tennis_serve_overlay(state, recent_only=False)

    if need_tb and tb_samples:
        state.tb_calib = TbCalibrator.fit(
            tb_samples,
            method="isotonic" if method_tb == "isotonic" else "platt",
            min_samples=TENNIS_TB_CALIB_MIN_SAMPLES,
        )

    if snaps and method_sets not in ("none", "off", "0", "false"):
        sets_rows = [
            SetsSample(
                p3_raw=float(pred.p_sets_3),
                y_three=1.0 if n_sets == 3 else 0.0,
                p_fav=p_fav,
                games=actual,
                n_sets=n_sets,
                exp_games_2=sum(g * p for g, p in (pred.games_pmf_2 or {}).items()),
                exp_games_3=sum(g * p for g, p in (pred.games_pmf_3 or {}).items()),
            )
            for pred, actual, n_sets, p_fav in snaps
        ]
        state.sets_calib = SetsCalibrator.fit(
            sets_rows,
            method=method_sets if method_sets in ("platt", "band_offset") else "isotonic",
            cond_shift=TENNIS_SETS_COND_SHIFT,
            min_samples=TENNIS_SETS_CALIB_MIN_SAMPLES,
        )

    if snaps and method_ou not in ("none", "off", "0", "false"):
        ou_rows: list[CalibSample] = []
        for pred, actual, _ns, p_fav in snaps:
            pred2 = apply_sets_calibrator(pred, state.sets_calib, p_fav)
            for line in lines:
                if abs(line - round(line)) < 1e-9 and actual == int(round(line)):
                    continue
                push = pred2.p_push(line)
                live = 1.0 - push
                p_over = pred2.p_over(line)
                p_cond = p_over / live if live > 1e-9 else p_over
                ou_rows.append(
                    CalibSample(
                        line=float(line),
                        p_raw=float(p_cond),
                        y_over=1.0 if actual > line else 0.0,
                        p_fav=float(p_fav),
                    )
                )
        state.totals_calib = TotalsCalibrator.fit(
            ou_rows,
            method="platt" if method_ou == "platt" else "isotonic",
            use_bands=TENNIS_TOTALS_CALIB_BANDS,
            min_samples=TENNIS_TOTALS_CALIB_MIN_SAMPLES,
        )

    state.built_at = time.time()
    return state


def save_state(state: TennisLiveState, path: Path | None = None) -> Path:
    dest = path or _DEFAULT_CACHE
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    return dest


def load_state_cache(
    path: Path | None = None,
    *,
    max_age_hours: float = 24.0,
) -> TennisLiveState | None:
    dest = path or _DEFAULT_CACHE
    if not dest.is_file():
        return None
    age_h = (time.time() - dest.stat().st_mtime) / 3600.0
    if age_h > max_age_hours:
        return None
    try:
        with dest.open("rb") as f:
            state = pickle.load(f)
        if isinstance(state, TennisLiveState) and getattr(state, "version", 0) >= _STATE_VERSION:
            return state
    except Exception:
        return None
    return None


def get_live_state(
    *,
    force_rebuild: bool = False,
    max_age_hours: float = 24.0,
    persist: bool = True,
    refresh_sackmann: bool = True,
) -> TennisLiveState:
    """
    Charge l'état PIT (cache disque si frais).

    Si refresh_sackmann : re-télécharge les CSV année courante périmés,
    puis force un rebuild Elo/service pour intégrer les nouveaux matchs.
    """
    refreshed: list[int] = []
    if refresh_sackmann:
        try:
            # force_rebuild CLI → re-télécharge l'in-season même s'il est frais
            refreshed = maybe_refresh_sackmann(force=force_rebuild)
            if refreshed:
                print(
                    f"[tennis_state] Sackmann refresh: {refreshed}",
                    flush=True,
                )
        except Exception as e:
            print(f"[tennis_state] Sackmann refresh skip: {e}", flush=True)
            refreshed = []
    if refreshed:
        force_rebuild = True
    if not force_rebuild:
        cached = load_state_cache(max_age_hours=max_age_hours)
        if cached is not None:
            # Même avec cache : nouveaux FINALS ESPN + stats service API-Tennis
            changed = 0
            try:
                changed += apply_espn_overlay(cached, recent_only=True)
            except Exception as e:
                print(f"[tennis_state] ESPN overlay cache skip: {e}", flush=True)
            try:
                changed += apply_api_tennis_serve_overlay(cached, recent_only=True)
            except Exception as e:
                print(f"[tennis_state] API-Tennis serve cache skip: {e}", flush=True)
            if changed and persist:
                save_state(cached)
            return cached
    state = build_live_state()
    if persist:
        save_state(state)
    return state


def _yyyymmdd_to_date(v: int) -> date | None:
    try:
        return datetime.strptime(str(int(v)), "%Y%m%d").date()
    except (TypeError, ValueError):
        return None


def _sackmann_pair_dates(matches) -> dict[frozenset, list[date]]:
    out: dict[frozenset, list[date]] = defaultdict(list)
    for m in matches:
        nw = normalize_player_name(m.winner_name)
        nl = normalize_player_name(m.loser_name)
        if not nw or not nl:
            continue
        d = _yyyymmdd_to_date(int(m.tourney_date))
        if d is None:
            continue
        out[frozenset({nw, nl})].append(d)
    return out


def _in_sackmann(
    pair_dates: dict[frozenset, list[date]],
    winner: str,
    loser: str,
    match_day: date,
    *,
    window_days: int = 21,
) -> bool:
    key = frozenset(
        {normalize_player_name(winner), normalize_player_name(loser)}
    )
    for d in pair_dates.get(key, []):
        if abs((match_day - d).days) <= window_days:
            return True
    return False


def apply_espn_overlay(
    state: TennisLiveState,
    *,
    sackmann_matches: list | None = None,
    recent_only: bool = False,
) -> int:
    """
    Met à jour Elo + fatigue avec les matchs FINAL ESPN absents de Sackmann.

    Pas de stats service ESPN → serve book inchangé (Elo ML reste frais).
    """
    if not TENNIS_ESPN_OVERLAY:
        return 0
    from tennis_results import (
        estimate_minutes,
        fetch_espn_atp_completed,
        fetch_espn_completed_range,
    )

    today = datetime.now(timezone.utc).date()
    pair_dates: dict[frozenset, list[date]] = {}
    if sackmann_matches is not None:
        pair_dates = _sackmann_pair_dates(sackmann_matches)
        max_td = max((m.tourney_date for m in sackmann_matches), default=0)
        start_d = _yyyymmdd_to_date(int(max_td)) if max_td else None
        if start_d is None:
            start_d = today - timedelta(days=int(TENNIS_ESPN_BACKFILL_DAYS))
        else:
            start_d = start_d - timedelta(days=7)
    elif recent_only:
        start_d = today - timedelta(days=14)
    else:
        start_d = today - timedelta(days=int(TENNIS_ESPN_BACKFILL_DAYS))

    try:
        if recent_only:
            catalog = fetch_espn_atp_completed()
            # + scoreboard « aujourd'hui » daté
            catalog = catalog + fetch_espn_atp_completed(
                dates=today.strftime("%Y%m%d")
            )
            # dedupe
            seen: set = set()
            uniq = []
            for m in catalog:
                if m.dedupe_key in seen:
                    continue
                seen.add(m.dedupe_key)
                uniq.append(m)
            catalog = uniq
        else:
            catalog = fetch_espn_completed_range(
                start_d,
                today,
                step_days=int(TENNIS_ESPN_STEP_DAYS),
            )
    except Exception as e:
        print(f"[tennis_state] ESPN fetch fail: {e}", flush=True)
        return 0

    if not hasattr(state, "espn_keys") or state.espn_keys is None:
        state.espn_keys = set()

    applied = 0
    catalog.sort(key=lambda m: m.start or datetime.min.replace(tzinfo=timezone.utc))
    for m in catalog:
        if m.start is None or m.total_games <= 0:
            continue
        day = m.start.astimezone(timezone.utc).date()
        if day < start_d:
            continue
        key = m.dedupe_key
        if key in state.espn_keys:
            continue
        if pair_dates and _in_sackmann(pair_dates, m.winner, m.loser, day):
            state.espn_keys.add(key)
            continue

        id_w = state.resolve_player(m.winner)
        id_l = state.resolve_player(m.loser)
        if id_w is None:
            id_w = "espn:" + normalize_player_name(m.winner).replace(" ", "_")
            state.register_name(id_w, m.winner)
        else:
            state.register_name(id_w, m.winner)
        if id_l is None:
            id_l = "espn:" + normalize_player_name(m.loser).replace(" ", "_")
            state.register_name(id_l, m.loser)
        else:
            state.register_name(id_l, m.loser)

        surface = m.surface or "Hard"
        state.elo.update_after_match(id_w, id_l, surface)
        mins = estimate_minutes(m.total_games, m.n_sets)
        state.fatigue.update_after_match(id_w, id_l, day, mins)
        state.espn_keys.add(key)
        state.n_matches += 1
        state.n_espn_overlay = int(getattr(state, "n_espn_overlay", 0)) + 1
        applied += 1

    if applied:
        state.built_at = time.time()
        print(
            f"[tennis_state] ESPN overlay: +{applied} match(s) Elo/fatigue "
            f"(total overlay={state.n_espn_overlay})",
            flush=True,
        )
    return applied


def apply_api_tennis_serve_overlay(
    state: TennisLiveState,
    *,
    recent_only: bool = False,
) -> int:
    """
    Met à jour ServeStatsBook avec les stats 1er/2e service API-Tennis.

    Nécessite API_TENNIS_KEY. Ne touche pas à l'Elo (déjà couvert par ESPN).
    """
    if not TENNIS_API_TENNIS_SERVE:
        return 0
    from tennis_api_tennis import api_tennis_key, fetch_finished_with_serve

    if not api_tennis_key():
        return 0

    today = datetime.now(timezone.utc).date()
    days = 5 if recent_only else int(TENNIS_API_TENNIS_BACKFILL_DAYS)
    start = today - timedelta(days=max(1, days))
    try:
        matches = fetch_finished_with_serve(
            start,
            today,
            chunk_days=int(TENNIS_API_TENNIS_CHUNK_DAYS),
        )
    except Exception as e:
        print(f"[tennis_state] API-Tennis fetch fail: {e}", flush=True)
        return 0

    if not hasattr(state, "api_tennis_serve_keys") or state.api_tennis_serve_keys is None:
        state.api_tennis_serve_keys = set()

    applied = 0
    for m in matches:
        if m.serve is None or not m.serve.valid:
            continue
        key = ("serve",) + m.dedupe_key
        if key in state.api_tennis_serve_keys:
            continue
        id_w = state.resolve_player(m.winner)
        id_l = state.resolve_player(m.loser)
        if id_w is None:
            id_w = "apit:" + normalize_player_name(m.winner).replace(" ", "_")
            state.register_name(id_w, m.winner)
        if id_l is None:
            id_l = "apit:" + normalize_player_name(m.loser).replace(" ", "_")
            state.register_name(id_l, m.loser)
        state.serve.update_from_stats(id_w, id_l, m.surface or "Hard", m.serve)
        state.api_tennis_serve_keys.add(key)
        state.n_api_tennis_serve = int(getattr(state, "n_api_tennis_serve", 0)) + 1
        applied += 1

    if applied:
        state.built_at = time.time()
        print(
            f"[tennis_state] API-Tennis serve: +{applied} match(s) "
            f"(total={state.n_api_tennis_serve})",
            flush=True,
        )
    return applied


def infer_surface(sport_key: str, title: str = "") -> str:
    """Heuristique surface depuis la clé / titre Odds API."""
    blob = f"{sport_key} {title}".lower()
    if any(x in blob for x in ("clay", "roland", "rome", "madrid", "monte.carlo", "bastad")):
        return "Clay"
    if any(
        x in blob
        for x in ("grass", "wimbledon", "halle", "queens", "s-hertogenbosch", "eastbourne")
    ):
        return "Grass"
    return "Hard"


def _self_check() -> None:
    from config_env import load_project_env

    load_project_env("tennis")
    assert normalize_player_name("Alexander Zverev") == "alexander zverev"
    assert infer_surface("tennis_atp_roland_garros", "Roland Garros") == "Clay"
    print("tennis_state OK")


if __name__ == "__main__":
    _self_check()
