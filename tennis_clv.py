"""
Suivi CLV paper tennis — parité NHL (+ raffinements NBA) :

1. À la prise : CoteClose = Cote (seed), CLV_OK=NON
2. Pré-match : rafraîchir CoteClose avec Pinnacle (Odds API ou API-Tennis)
3. Gel = état officiel ESPN PRE→LIVE/POST (comme NHL FUT/PRE→LIVE) ;
   horloge CommenceTime en secours si ESPN muet
4. Dernière cote plausible avant gel = closing
5. Secours Odds historical tip−N si jamais tracké (style NBA)
6. Garde plausibilité : rejeter écart absurde vs prise (blowout live)

Usage :
  python tennis_clv.py --track
  python tennis_clv.py --settle
  python tennis_clv.py --report
  python tennis_clv.py --repair
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from config_env import load_project_env

load_project_env("tennis")

from tennis_params import (
    TENNIS_API_TENNIS_ODDS,
    TENNIS_API_TENNIS_ODDS_DAYS,
    TENNIS_API_TENNIS_ODDS_TZ,
    TENNIS_CLV_HISTORIQUE_ACTIF,
    TENNIS_CLV_HISTORIQUE_MINUTES,
    TENNIS_CLV_MAX_DEV_REL,
    TENNIS_CLV_USE_ESPN_STATE,
    TENNIS_JOURNAL_PATH,
)

_ROOT = Path(__file__).resolve().parent
JOURNAL_PATH = Path(TENNIS_JOURNAL_PATH)
API_ODDS_KEY = os.environ.get("API_ODDS_KEY", "")
TENNIS_BOOKMAKER = os.environ.get("TENNIS_BOOKMAKER", "pinnacle")
TENNIS_REGIONS = os.environ.get("TENNIS_REGIONS", "eu")

CLV_COLS = [
    "CommenceTime",
    "CoteClose",
    "CLV",
    "CLV_OK",
    "Resultat",
    "PnL",
]

# Ordre canonique après CLV (évite décalage Resultat↔CLV_OK à l'append)
_CANON_TAIL = ("CoteClose", "CLV", "CLV_OK", "Resultat", "PnL")


def _log(msg: str, level: str = "info") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    prefix = {"warning": "!", "error": "X"}.get(level, "CLV")
    print(f"[{ts}] {prefix} {msg}", flush=True)


def _read_rows(path: Path) -> tuple[list[str], list[dict]]:
    if not path.is_file():
        return [], []
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        fields = list(r.fieldnames or [])
        rows = list(r)
    for c in CLV_COLS:
        if c not in fields:
            fields.append(c)
    return fields, rows


def _normalize_fields(fields: list[str]) -> list[str]:
    """Force l'ordre …, CoteClose, CLV, CLV_OK, Resultat, PnL."""
    base = [c for c in fields if c not in _CANON_TAIL]
    # garder l'ordre d'apparition hors queue
    seen = set()
    ordered = []
    for c in base:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    for c in _CANON_TAIL:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered


def _write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = _normalize_fields(list(fields))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})
    try:
        from tennis_journal import publier_journal_dashboard

        publier_journal_dashboard(path)
    except Exception as e:
        _log(f"publish dashboard skip: {e}", level="warning")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _cote_clv_plausible(
    cote_prise,
    cote_clv,
    max_dev_rel: float | None = None,
) -> bool:
    """Rejette les blowouts live (ex. 1.90 → 4.50) — même garde NBA/NHL."""
    max_dev = float(TENNIS_CLV_MAX_DEV_REL) if max_dev_rel is None else float(max_dev_rel)
    try:
        prise = float(cote_prise)
        clv = float(cote_clv)
    except (TypeError, ValueError):
        return False
    if prise <= 1.0 or clv <= 1.0:
        return False
    return abs(clv - prise) / prise <= max_dev


def _match_deja_tippe(
    commence_time: str | None,
    maintenant: datetime | None = None,
    *,
    date_prise: str | None = None,
) -> bool:
    """
    True si tip horaire déjà passé (repli si ESPN muet).
    Sans CommenceTime : geler si la prise a >3 h.
    """
    now = maintenant or datetime.now(timezone.utc)
    tip = _parse_iso(commence_time)
    if tip is not None:
        return now >= tip
    if date_prise:
        try:
            prise_dt = datetime.strptime(date_prise.strip()[:19], "%Y-%m-%d %H:%M:%S")
            prise_dt = prise_dt.replace(tzinfo=timezone.utc)
            if (now - prise_dt).total_seconds() > 3 * 3600:
                return True
        except ValueError:
            pass
    return False


def _match_clv_fige(
    row: dict,
    *,
    maintenant: datetime | None = None,
    espn_catalog=None,
) -> bool:
    """
    True → ne plus maj CoteClose (match commencé / fini).

    Priorité comme NHL : état officiel PRE uniquement ; horloge tip en secours.
    """
    maintenant = maintenant or datetime.now(timezone.utc)
    if TENNIS_CLV_USE_ESPN_STATE:
        try:
            from tennis_results import find_espn_status

            tip = _parse_iso(row.get("CommenceTime"))
            st = find_espn_status(
                row.get("PlayerA") or "",
                row.get("PlayerB") or "",
                commence=tip,
                catalog=espn_catalog,
            )
            if st is not None:
                return st.state != "PRE"
        except Exception:
            pass
    return _match_deja_tippe(
        row.get("CommenceTime"),
        maintenant,
        date_prise=row.get("Date"),
    )


def _clv_pct(cote_prise, cote_close) -> str:
    try:
        p = float(cote_prise)
        c = float(cote_close)
    except (TypeError, ValueError):
        return ""
    if p <= 1.0 or c <= 1.0:
        return ""
    return f"{(p / c - 1.0) * 100:.2f}"


def _resultat_vide(row: dict) -> bool:
    """
    True si pas encore réglé.

    Bug schema (ajout CLV_OK) : certaines lignes ont Resultat='NON'
    (valeur DryRun/CLV_OK décalée) — à traiter comme vide.
    """
    r = (row.get("Resultat") or "").strip().upper()
    return r in ("", "NON", "NONE", "NA", "N/A", "-")


def _statut_en_attente(row: dict) -> bool:
    return (row.get("Statut") or "EN ATTENTE").strip().upper() in (
        "EN ATTENTE",
        "OUVERT",
        "",
    )


def reparer_resultat_non(path: Path | None = None) -> int:
    """Efface Resultat=NON parasite sur les paris encore EN ATTENTE."""
    dest = path or JOURNAL_PATH
    fields, rows = _read_rows(dest)
    if not rows:
        return 0
    n = 0
    for row in rows:
        if not _statut_en_attente(row):
            continue
        r = (row.get("Resultat") or "").strip().upper()
        if r == "NON":
            row["Resultat"] = ""
            if not (row.get("PnL") or "").strip():
                row["PnL"] = ""
            n += 1
    if n:
        _write_rows(dest, fields, rows)
        _log(f"repare Resultat=NON → vide sur {n} pari(s) EN ATTENTE")
    return n


def _clv_non_trackee(row: dict) -> bool:
    """True si close jamais capturée (CLV_OK≠OUI et prise≈close)."""
    if str(row.get("CLV_OK") or "").strip().upper() == "OUI":
        return False
    try:
        return abs(float(row.get("Cote")) - float(row.get("CoteClose"))) < 1e-9
    except (TypeError, ValueError):
        return True


def _is_apitennis_event(row: dict) -> bool:
    eid = str(row.get("EventId") or "")
    sk = str(row.get("SportKey") or "")
    return eid.startswith("apitennis_") or sk.startswith("api_tennis")


def _fetch_sport_odds(sport_key: str) -> list[dict]:
    if not API_ODDS_KEY or not sport_key or sport_key.startswith("api_tennis"):
        return []
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    try:
        r = requests.get(
            url,
            params={
                "apiKey": API_ODDS_KEY,
                "regions": TENNIS_REGIONS,
                "markets": "h2h,totals",
                "bookmakers": TENNIS_BOOKMAKER,
                "oddsFormat": "decimal",
            },
            timeout=20,
        )
        if r.status_code != 200:
            return []
        return r.json() or []
    except Exception:
        return []


def _fetch_apitennis_odds_map() -> dict[str, dict]:
    """Events API-Tennis shape Odds API, indexés par EventId apitennis_*."""
    if not TENNIS_API_TENNIS_ODDS:
        return {}
    try:
        from tennis_api_tennis import api_tennis_key, fetch_upcoming_odds_events

        if not api_tennis_key():
            return {}
        events = fetch_upcoming_odds_events(
            days_ahead=max(1, int(TENNIS_API_TENNIS_ODDS_DAYS)),
            bookmaker_key=TENNIS_BOOKMAKER,
            tz_name=TENNIS_API_TENNIS_ODDS_TZ,
        )
    except Exception as e:
        _log(f"API-Tennis odds CLV skip: {e}", level="warning")
        return {}
    out: dict[str, dict] = {}
    for ev in events:
        eid = ev.get("id")
        if eid:
            out[str(eid)] = ev
    return out


def _extract_cote(event: dict, marche: str, selection: str) -> float | None:
    home = event.get("home_team") or ""
    away = event.get("away_team") or ""
    for book in event.get("bookmakers") or []:
        if book.get("key") != TENNIS_BOOKMAKER:
            continue
        for market in book.get("markets") or []:
            key = market.get("key")
            if key == "h2h" and marche in ("ML_home", "ML_away"):
                target = home if marche == "ML_home" else away
                for o in market.get("outcomes") or []:
                    if (o.get("name") or "").strip() == target:
                        return float(o["price"])
                for o in market.get("outcomes") or []:
                    if (o.get("name") or "").strip() == selection:
                        return float(o["price"])
            elif key == "totals" and marche.startswith("OU_"):
                parts = marche.split("_")
                if len(parts) < 3:
                    continue
                side = parts[1].lower()
                try:
                    line = float(parts[2])
                except ValueError:
                    continue
                for o in market.get("outcomes") or []:
                    point = o.get("point")
                    if point is None:
                        continue
                    if abs(float(point) - line) > 0.05:
                        continue
                    name = str(o.get("name", "")).strip().lower()
                    if name == side:
                        return float(o["price"])
    return None


def _fetch_historical_tip_odds(sport_key: str, tip_utc: datetime) -> list[dict]:
    """Snapshot Odds API à tip−N min (secours NBA-style, pas dispo pour apitennis_)."""
    if (
        not TENNIS_CLV_HISTORIQUE_ACTIF
        or not API_ODDS_KEY
        or not sport_key
        or sport_key.startswith("api_tennis")
    ):
        return []
    instant = tip_utc - timedelta(minutes=max(float(TENNIS_CLV_HISTORIQUE_MINUTES), 1.0))
    date_str = instant.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        r = requests.get(
            f"https://api.the-odds-api.com/v4/historical/sports/{sport_key}/odds",
            params={
                "apiKey": API_ODDS_KEY,
                "regions": TENNIS_REGIONS,
                "markets": "h2h,totals",
                "bookmakers": TENNIS_BOOKMAKER,
                "oddsFormat": "decimal",
                "date": date_str,
            },
            timeout=25,
        )
        if r.status_code != 200:
            return []
        payload = r.json() or {}
        data = payload.get("data", payload) if isinstance(payload, dict) else payload
        return data if isinstance(data, list) else []
    except Exception as e:
        _log(f"CLV historique {sport_key}: {e}", level="warning")
        return []


def _appliquer_maj_close(row: dict, nv: float, *, mark_ok: bool = True) -> bool:
    """Écrit CoteClose/CLV/CLV_OK si plausible. True si prix changé ou 1er OK."""
    prise = row.get("Cote")
    old = row.get("CoteClose") or prise
    if not _cote_clv_plausible(prise, nv):
        _log(
            f"CLV ignore (ecart trop fort) {row.get('Selection')} : "
            f"prise {prise} → {nv}",
            level="warning",
        )
        return False
    changed = False
    try:
        old_f = float(old) if old else 0.0
    except ValueError:
        old_f = 0.0
    if abs(nv - old_f) >= 1e-6:
        row["CoteClose"] = f"{nv:.3f}"
        row["CLV"] = _clv_pct(prise, nv)
        changed = True
    if mark_ok and str(row.get("CLV_OK") or "").strip().upper() != "OUI":
        row["CLV_OK"] = "OUI"
        changed = True
    elif mark_ok:
        row["CLV_OK"] = "OUI"
    return changed


def reparer_clv_aberrants(path: Path | None = None) -> int:
    """Remet CoteClose = Cote si écart absurde (CLV live post-tip)."""
    dest = path or JOURNAL_PATH
    fields, rows = _read_rows(dest)
    if not rows:
        return 0
    n = 0
    for row in rows:
        prise = row.get("Cote")
        close = row.get("CoteClose")
        if prise and close and not _cote_clv_plausible(prise, close):
            row["CoteClose"] = prise
            row["CLV"] = "0.00"
            row["CLV_OK"] = "NON"
            n += 1
    if n:
        _write_rows(dest, fields, rows)
        _log(
            f"repare {n} ligne(s) CoteClose aberrante "
            f"(ecart >{TENNIS_CLV_MAX_DEV_REL:.0%} vs prise) → reset a Cote"
        )
    return n


def _backfill_clv_historique(rows: list[dict]) -> int:
    """Secours tip−N Odds API si jamais tracké en pré-match (comme NBA)."""
    if not TENNIS_CLV_HISTORIQUE_ACTIF:
        return 0
    cache: dict[tuple[str, str], list[dict]] = {}
    n = 0
    now = datetime.now(timezone.utc)
    for row in rows:
        if not _clv_non_trackee(row):
            continue
        if _is_apitennis_event(row):
            continue
        tip = _parse_iso(row.get("CommenceTime"))
        if tip is None or now < tip:
            continue
        sk = row.get("SportKey") or ""
        if not sk or sk.startswith("api_tennis"):
            continue
        key = (sk, tip.strftime("%Y-%m-%dT%H:%M"))
        if key not in cache:
            cache[key] = _fetch_historical_tip_odds(sk, tip)
        events = cache[key]
        if not events:
            continue
        eid = row.get("EventId") or ""
        event = next((e for e in events if e.get("id") == eid), None)
        if event is None:
            pa = (row.get("PlayerA") or "").strip()
            pb = (row.get("PlayerB") or "").strip()
            for e in events:
                home, away = e.get("home_team") or "", e.get("away_team") or ""
                if {home, away} == {pa, pb}:
                    event = e
                    break
        if not event:
            continue
        nv = _extract_cote(event, row.get("Marche") or "", row.get("Selection") or "")
        if nv is None:
            continue
        if _appliquer_maj_close(row, nv, mark_ok=True):
            n += 1
    return n


def traquer_et_actualiser_clv(path: Path | None = None) -> int:
    """
    Met à jour CoteClose uniquement en pré-match (comme NHL).

    Gel : ESPN LIVE/POST (prioritaire) sinon CommenceTime.
    Close = dernière cote Pinnacle plausible avant gel.
    """
    dest = path or JOURNAL_PATH
    fields, rows = _read_rows(dest)
    if not rows:
        _log("journal vide")
        return 0

    seeded = 0
    for row in rows:
        if (row.get("Statut") or "") != "EN ATTENTE":
            continue
        if not (row.get("CoteClose") or "").strip() and row.get("Cote"):
            row["CoteClose"] = row["Cote"]
            row["CLV"] = "0.00"
            if not (row.get("CLV_OK") or "").strip():
                row["CLV_OK"] = "NON"
            seeded += 1
        elif not (row.get("CLV_OK") or "").strip():
            row["CLV_OK"] = "NON"
            seeded += 1

    maintenant = datetime.now(timezone.utc)
    espn_catalog = None
    if TENNIS_CLV_USE_ESPN_STATE:
        try:
            from tennis_results import fetch_espn_atp_statuses

            espn_catalog = fetch_espn_atp_statuses()
            _log(f"ESPN etats CLV: {len(espn_catalog)} match(s) scoreboard")
        except Exception as e:
            _log(f"ESPN etats CLV skip: {e}", level="warning")
            espn_catalog = []

    need_odds: dict[str, list[int]] = defaultdict(list)
    need_apitennis: list[int] = []
    for i, row in enumerate(rows):
        if (row.get("Statut") or "") != "EN ATTENTE":
            continue
        if _match_clv_fige(row, maintenant=maintenant, espn_catalog=espn_catalog):
            continue
        if _is_apitennis_event(row):
            need_apitennis.append(i)
        else:
            sk = row.get("SportKey") or ""
            if sk:
                need_odds[sk].append(i)

    updated = 0
    odds_by_event: dict[str, dict] = {}
    for sk in need_odds:
        for ev in _fetch_sport_odds(sk):
            eid = ev.get("id")
            if eid:
                odds_by_event[str(eid)] = ev

    if need_apitennis:
        for eid, ev in _fetch_apitennis_odds_map().items():
            odds_by_event[eid] = ev

    track_idxs = [i for idxs in need_odds.values() for i in idxs] + need_apitennis
    for i in track_idxs:
        row = rows[i]
        if _match_clv_fige(row, maintenant=maintenant, espn_catalog=espn_catalog):
            continue
        eid = str(row.get("EventId") or "")
        event = odds_by_event.get(eid)
        if not event:
            continue
        nv = _extract_cote(
            event, row.get("Marche") or "", row.get("Selection") or ""
        )
        if nv is None:
            continue
        if _appliquer_maj_close(row, nv, mark_ok=True):
            updated += 1

    hist_n = _backfill_clv_historique(rows)

    if updated or seeded or hist_n:
        _write_rows(dest, fields, rows)
    _log(
        f"track pre-match: {updated} maj, {seeded} seed, "
        f"{hist_n} historique tip−{TENNIS_CLV_HISTORIQUE_MINUTES:g}min ; "
        f"LIVE/POST geles (pas de live)"
    )
    return updated + hist_n


# Alias rétrocompat (ancien nom trompeur — ne plus capturer post-tip)
def update_closing_odds(path: Path | None = None) -> int:
    return traquer_et_actualiser_clv(path)


def _fetch_scores(sport_key: str, days_from: int = 3) -> list[dict]:
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/scores/"
    try:
        r = requests.get(
            url,
            params={"apiKey": API_ODDS_KEY, "daysFrom": days_from},
            timeout=20,
        )
        if r.status_code != 200:
            return []
        return r.json() or []
    except Exception:
        return []


def _apply_settle_row(
    row: dict,
    *,
    won: bool | None,
    detail: str = "",
) -> bool:
    """Applique W/L/P + PnL. won=None → push/void. Retourne True si modifié."""
    if not _resultat_vide(row):
        return False
    cote = float(row.get("Cote") or 0)
    mise = float(row.get("Mise") or 0)
    if row.get("CoteClose"):
        row["CLV"] = _clv_pct(row.get("Cote"), row.get("CoteClose"))
    row["Statut"] = "REGLE"
    if won is None:
        row["Resultat"] = "P"  # push / void (walkover, ligne pile)
        row["PnL"] = "0.00"
    elif won:
        row["Resultat"] = "W"
        row["PnL"] = f"{mise * (cote - 1.0):.2f}"
    else:
        row["Resultat"] = "L"
        row["PnL"] = f"{-mise:.2f}"
    if detail:
        _log(f"settle {row.get('Selection')} → {row['Resultat']} ({detail})")
    return True


def _apitennis_void_or_winner(row: dict) -> tuple[str | None, str]:
    """
    Secours API-Tennis pour forfait / résultat.

    Retourne ('void'|'home'|'away'|None, detail).
    """
    eid = str(row.get("EventId") or "")
    if not eid.startswith("apitennis_"):
        return None, ""
    ek = eid.replace("apitennis_", "", 1)
    tip = _parse_iso(row.get("CommenceTime"))
    try:
        from datetime import date, timedelta

        from tennis_api_tennis import fetch_fixtures

        day = (
            tip.astimezone(timezone.utc).date()
            if tip is not None
            else datetime.now(timezone.utc).date()
        )
        rows = fetch_fixtures(day - timedelta(days=1), day + timedelta(days=1))
    except Exception as e:
        _log(f"API-Tennis settle skip: {e}", level="warning")
        return None, ""
    for fx in rows:
        if str(fx.get("event_key") or "") != ek:
            continue
        status = str(fx.get("event_status") or "").strip().lower()
        winner = str(fx.get("event_winner") or "").strip().lower()
        if any(
            k in status
            for k in ("walk", "wo", "cancel", "abandon", "postpon")
        ):
            return "void", f"api_tennis {fx.get('event_status')}"
        if status in ("finished", "ended", "retired") or winner in (
            "first player",
            "second player",
            "first",
            "second",
            "1",
            "2",
        ):
            if winner in ("first player", "first", "1"):
                return "home", f"api_tennis {status}"
            if winner in ("second player", "second", "2"):
                return "away", f"api_tennis {status}"
        break
    return None, ""


def _espn_catalog_for_pending(pending: list[dict]):
    """
    Scoreboards ESPN sur la plage des tips en attente (pas seulement aujourd'hui).

    Sans ça, les matchs d'il y a 2–4 j restent EN ATTENTE à jamais.
    """
    from datetime import date, timedelta

    from tennis_results import fetch_espn_completed_range

    tips: list[date] = []
    for r in pending:
        tip = _parse_iso(r.get("CommenceTime"))
        if tip is not None:
            tips.append(tip.astimezone(timezone.utc).date())
    today = datetime.now(timezone.utc).date()
    if tips:
        start = min(tips) - timedelta(days=1)
        end = max(max(tips), today) + timedelta(days=1)
    else:
        start = today - timedelta(days=7)
        end = today
    # Limiter l'historique pour rester léger (PA)
    if (end - start).days > 14:
        start = end - timedelta(days=14)
    return fetch_espn_completed_range(start, end, step_days=1)


def settle_results(path: Path | None = None, *, days_from: int | None = None) -> int:
    """
    Règle les paris EN ATTENTE :
    - ML : scores Odds API (sets) puis secours ESPN
    - O/U jeux : total jeux ESPN (Odds API ne fournit pas les jeux)
    """
    from tennis_params import TENNIS_SETTLE_DAYS_FROM, TENNIS_SETTLE_ESPN
    from tennis_results import find_espn_match, ou_won, parse_ou_marche

    dest = path or JOURNAL_PATH
    # D'abord nettoyer Resultat=NON (schema CLV_OK) sinon rien n'est réglé
    reparer_resultat_non(dest)
    fields, rows = _read_rows(dest)
    if not rows:
        return 0
    df = int(days_from if days_from is not None else TENNIS_SETTLE_DAYS_FROM)
    df = max(1, min(3, df))  # Odds API scores: daysFrom 1..3
    pending = [
        r
        for r in rows
        if _statut_en_attente(r) and _resultat_vide(r)
    ]
    if not pending:
        _log("resultats regles: 0 (rien en attente)")
        return 0

    sports = {
        r.get("SportKey") or ""
        for r in pending
        if r.get("SportKey") and not str(r.get("SportKey")).startswith("api_tennis")
    }
    scores_by_event: dict[str, dict] = {}
    for sk in sports:
        for ev in _fetch_scores(sk, days_from=df):
            if ev.get("completed") and ev.get("id"):
                scores_by_event[ev["id"]] = ev

    espn_catalog = None
    if TENNIS_SETTLE_ESPN:
        try:
            espn_catalog = _espn_catalog_for_pending(pending)
            _log(f"ESPN settle catalog: {len(espn_catalog)} match(s) FINAL (plage tips)")
        except Exception as e:
            _log(f"ESPN settle skip: {e}", level="warning")
            espn_catalog = []

    settled = 0
    for row in rows:
        if not _resultat_vide(row):
            continue
        if not _statut_en_attente(row):
            continue
        marche = row.get("Marche") or ""
        eid = row.get("EventId") or ""
        pa = row.get("PlayerA") or ""
        pb = row.get("PlayerB") or ""
        tip = _parse_iso(row.get("CommenceTime"))

        # --- ML via Odds API ---
        if marche in ("ML_home", "ML_away"):
            ev = scores_by_event.get(eid)
            if ev:
                scores = ev.get("scores") or []
                try:
                    by_name = {s["name"]: int(float(s["score"])) for s in scores}
                except (KeyError, TypeError, ValueError):
                    by_name = {}
                home = ev.get("home_team") or ""
                away = ev.get("away_team") or ""
                if home in by_name and away in by_name:
                    # ignore scores 0-0 douteux (walkover mal renseigné)
                    if by_name[home] + by_name[away] > 0:
                        won = (
                            by_name[home] > by_name[away]
                            if marche == "ML_home"
                            else by_name[away] > by_name[home]
                        )
                        if _apply_settle_row(
                            row, won=won, detail=f"odds sets {by_name[home]}-{by_name[away]}"
                        ):
                            settled += 1
                        continue
            # secours ESPN (indispensable pour api_tennis_atp + walkovers)
            if espn_catalog is not None:
                m = find_espn_match(pa, pb, commence=tip, catalog=espn_catalog)
                if m is not None:
                    if m.is_void:
                        if _apply_settle_row(
                            row, won=None, detail=f"void {m.void_reason} ({m.note})"
                        ):
                            settled += 1
                        continue
                    from tennis_state import normalize_player_name

                    sel = normalize_player_name(row.get("Selection") or "")
                    w_norm = normalize_player_name(m.winner)
                    won = sel == w_norm or (
                        sel and w_norm and (sel in w_norm or w_norm in sel)
                    )
                    if not won:
                        if marche == "ML_home":
                            won = normalize_player_name(pa) == w_norm or _names_close(
                                pa, m.winner
                            )
                        else:
                            won = normalize_player_name(pb) == w_norm or _names_close(
                                pb, m.winner
                            )
                    if _apply_settle_row(
                        row, won=won, detail=f"espn {m.note or m.total_games}g"
                    ):
                        settled += 1
                    continue
            # secours API-Tennis (Walk Over / finished)
            side_at, det = _apitennis_void_or_winner(row)
            if side_at == "void":
                if _apply_settle_row(row, won=None, detail=f"void {det}"):
                    settled += 1
            elif side_at in ("home", "away"):
                won = (marche == "ML_home" and side_at == "home") or (
                    marche == "ML_away" and side_at == "away"
                )
                if _apply_settle_row(row, won=won, detail=det):
                    settled += 1
            else:
                _log(
                    f"ML pending (pas de score ESPN/API-Tennis): {pa} vs {pb} {marche}",
                    level="warning",
                )
            continue

        # --- O/U jeux via ESPN ---
        ou = parse_ou_marche(marche)
        if ou is None:
            continue
        if espn_catalog is None:
            continue
        side, line = ou
        m = find_espn_match(pa, pb, commence=tip, catalog=espn_catalog)
        if m is None:
            # Walk Over API-Tennis → void O/U aussi (match non joué)
            side_at, det = _apitennis_void_or_winner(row)
            if side_at == "void":
                if _apply_settle_row(row, won=None, detail=f"void {det}"):
                    settled += 1
            else:
                _log(
                    f"OU pending (pas de score ESPN): {pa} vs {pb} {marche}",
                    level="warning",
                )
            continue
        if m.is_void:
            if _apply_settle_row(
                row, won=None, detail=f"void {m.void_reason} ({m.note})"
            ):
                settled += 1
            continue
        verdict = ou_won(m.total_games, line, side)
        detail = f"espn total_jeux={m.total_games} line={line} {side}"
        if _apply_settle_row(row, won=verdict, detail=detail):
            settled += 1

    if settled:
        _write_rows(dest, fields, rows)
    _log(f"resultats regles: {settled} (ML Odds/ESPN + O/U ESPN)")
    return settled


def regler_skips_tennis(path) -> int:
    """Règle le journal des écartés avec la même source de scores que le paper."""
    from skips_journal import regler_skips
    from tennis_params import TENNIS_SETTLE_DAYS_FROM, TENNIS_SETTLE_ESPN
    from tennis_results import find_espn_match, ou_won, parse_ou_marche

    dest = Path(path)
    if not dest.is_file():
        return 0
    with dest.open(encoding="utf-8", newline="") as f:
        pending = [r for r in csv.DictReader(f) if (r.get("Statut") or "") == "ECARTE"]
    if not pending:
        return 0

    sports = {
        (r.get("Ligue") or "")
        for r in pending
        if r.get("Ligue") and not str(r.get("Ligue")).startswith("api_tennis")
    }
    scores_by_event = {}
    df = max(1, min(3, int(TENNIS_SETTLE_DAYS_FROM)))
    for sk in sports:
        for ev in _fetch_scores(sk, days_from=df):
            if ev.get("completed") and ev.get("id"):
                scores_by_event[ev["id"]] = ev

    espn_catalog = []
    if TENNIS_SETTLE_ESPN:
        pseudo = []
        for r in pending:
            pseudo.append({
                "PlayerA": r.get("Domicile") or "",
                "PlayerB": r.get("Exterieur") or "",
                "CommenceTime": r.get("Kickoff") or "",
                "SportKey": r.get("Ligue") or "",
            })
        try:
            espn_catalog = _espn_catalog_for_pending(pseudo)
        except Exception:
            espn_catalog = []

    def _settle(row):
        marche = row.get("Marche") or ""
        eid = row.get("ID_Match") or ""
        pa = row.get("Domicile") or ""
        pb = row.get("Exterieur") or ""
        tip = _parse_iso(row.get("Kickoff"))
        cote = float(row.get("Cote_Ref") or 0)
        won = None
        decided = False
        if marche in ("ML_home", "ML_away"):
            ev = scores_by_event.get(eid)
            if ev:
                try:
                    by_name = {s["name"]: int(float(s["score"])) for s in (ev.get("scores") or [])}
                except (KeyError, TypeError, ValueError):
                    by_name = {}
                home = ev.get("home_team") or ""
                away = ev.get("away_team") or ""
                if home in by_name and away in by_name and by_name[home] + by_name[away] > 0:
                    won = by_name[home] > by_name[away] if marche == "ML_home" else by_name[away] > by_name[home]
                    decided = True
            if not decided and espn_catalog:
                m = find_espn_match(pa, pb, commence=tip, catalog=espn_catalog)
                if m is not None:
                    if m.is_void:
                        return {"statut": "VOID_FICTIF", "resultat": "VOID", "pl": "0.00"}
                    from tennis_state import normalize_player_name
                    sel = normalize_player_name(row.get("Selection") or "")
                    w_norm = normalize_player_name(m.winner)
                    won = sel == w_norm or (sel and w_norm and (sel in w_norm or w_norm in sel))
                    decided = True
        else:
            ou = parse_ou_marche(marche)
            if ou is None or not espn_catalog:
                return None
            side, line = ou
            m = find_espn_match(pa, pb, commence=tip, catalog=espn_catalog)
            if m is None:
                return None
            if m.is_void:
                return {"statut": "VOID_FICTIF", "resultat": "VOID", "pl": "0.00"}
            verdict = ou_won(m.total_games, line, side)
            if verdict is None:
                return {"statut": "PUSH_FICTIF", "resultat": "PUSH", "pl": "0.00"}
            won = verdict
            decided = True
        if not decided:
            return None
        if won is None:
            return {"statut": "PUSH_FICTIF", "resultat": "PUSH", "pl": "0.00"}
        pl = round(cote - 1.0, 2) if won else -1.0
        return {
            "statut": "GAGNE_FICTIF" if won else "PERDU_FICTIF",
            "resultat": "GAGNE" if won else "PERDU",
            "pl": f"{pl:.2f}",
        }

    return regler_skips(str(dest), _settle)


def _names_close(a: str, b: str) -> bool:
    from tennis_state import normalize_player_name

    na, nb = normalize_player_name(a), normalize_player_name(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta, tb = na.split(), nb.split()
    return bool(ta and tb and ta[-1] == tb[-1] and ta[0][:1] == tb[0][:1])


def print_report(path: Path | None = None) -> None:
    dest = path or JOURNAL_PATH
    _, rows = _read_rows(dest)
    if not rows:
        _log("journal vide")
        return
    # Recalcule CLV depuis Cote / CoteClose (source de vérité = prix, pas %)
    with_clv = []
    for r in rows:
        close = r.get("CoteClose") or ""
        prise = r.get("Cote") or ""
        if not close or not prise:
            continue
        try:
            p, c = float(prise), float(close)
        except ValueError:
            continue
        if p <= 1.0 or c <= 1.0:
            continue
        # Exclure seed identique non informatif seulement si voulu — garder tous
        with_clv.append((r, p / c - 1.0))

    print("=== CLV paper tennis ===")
    print(f"lignes journal={len(rows)}  avec close={len(with_clv)}")
    if with_clv:
        vals = [v for _, v in with_clv]
        print(f"CLV moyen={sum(vals) / len(vals) * 100:+.2f}%  n={len(vals)}")
        by_m: dict[str, list[float]] = defaultdict(list)
        for r, v in with_clv:
            m = r.get("Marche") or "?"
            key = "ML" if m.startswith("ML") else ("OU" if m.startswith("OU") else m)
            by_m[key].append(v)
        for k, vs in sorted(by_m.items()):
            print(f"  {k}: n={len(vs)}  CLV moy={sum(vs) / len(vs) * 100:+.2f}%")
    settled = [r for r in rows if (r.get("Resultat") or "").strip() in ("W", "L")]
    if settled:
        pnl = sum(float(r.get("PnL") or 0) for r in settled)
        nw = sum(1 for r in settled if r["Resultat"] == "W")
        print(f"P&L paper regle: {pnl:+.2f} €  ({nw}/{len(settled)} W)")


def main() -> int:
    p = argparse.ArgumentParser(description="CLV paper tennis (pre-tip only)")
    p.add_argument("--track", action="store_true", help="MAJ CoteClose pre-tip seulement")
    p.add_argument("--update-close", action="store_true", help="alias de --track")
    p.add_argument("--settle", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--repair", action="store_true", help="Reset CoteClose aberrantes")
    p.add_argument("--journal", type=Path, default=None)
    args = p.parse_args()
    path = args.journal
    ran = False
    if args.repair:
        reparer_clv_aberrants(path)
        ran = True
    if args.track or args.update_close:
        if not API_ODDS_KEY:
            _log("API_ODDS_KEY manquante", level="error")
            return 1
        traquer_et_actualiser_clv(path)
        ran = True
    if args.settle:
        # ESPN suffit pour api_tennis_atp ; Odds API optionnel pour ML Odds
        settle_results(path)
        ran = True
    if args.report or not ran:
        print_report(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
