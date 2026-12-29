"""
Sniper foot CLV — bot dédié (paper), indépendant de sniper_bot_foot.py (xG).

Prend un ticket seulement si le score empirique (poche ligue + segment) et
les filtres steam/cote prédisent une CLV > 0 au KO.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config_env import load_project_env

load_project_env("foot_clv")  # common.env puis env/foot_clv.env

from foot_clv.proxies import LIGUE_NOMS, LIGUE_ODDS_KEY
from foot_clv.score import decide_live_candidate, load_rules
from foot_clv.steam import evaluate_steam, record_snapshot
from skips_journal import (
    actualiser_clv as skips_actualiser_clv,
    chemin_skips,
    enregistrer_skip,
    kickoff_passe,
    marquer_pris as skips_marquer_pris,
    publier_skips,
    regler_skips,
    skips_actif,
    skips_edge_min_pct,
)

SKIPS_NOM_FOOT_CLV = "journal_skips_foot_clv.csv"
FICHIER_SKIPS_FOOT_CLV = chemin_skips(SKIPS_NOM_FOOT_CLV) if os.path.isdir("/home/chienblanc/data") else str(ROOT / SKIPS_NOM_FOOT_CLV)

API_ODDS_KEY = os.environ.get("API_ODDS_KEY", "")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

FOOT_CLV_DRY_RUN = os.environ.get("FOOT_CLV_DRY_RUN", "true").lower() in ("1", "true", "yes", "on")
FOOT_CLV_FLAT_U = float(os.environ.get("FOOT_CLV_FLAT_U", "1.0"))
FOOT_CLV_SCAN_HEURES_MAX = float(os.environ.get("FOOT_CLV_SCAN_HEURES_MAX", "36"))
FOOT_CLV_SCAN_HEURES_MIN = float(os.environ.get("FOOT_CLV_SCAN_HEURES_MIN", "6"))
FOOT_CLV_MARCHES = {
    m.strip() for m in os.environ.get("FOOT_CLV_MARCHES", "spreads,totals").split(",") if m.strip()
}
FOOT_CLV_COTE_MIN = float(os.environ.get("FOOT_CLV_COTE_MIN", "1.90"))
FOOT_CLV_COTE_MAX = float(os.environ.get("FOOT_CLV_COTE_MAX", "2.40"))
FOOT_CLV_SCORE_MIN = float(os.environ.get("FOOT_CLV_SCORE_MIN", "0.003"))
FOOT_CLV_STEAM_ACTIF = os.environ.get("FOOT_CLV_STEAM_ACTIF", "true").lower() in ("1", "true", "yes", "on")
FOOT_CLV_STEAM_MIN_AGE_MIN = float(os.environ.get("FOOT_CLV_STEAM_MIN_AGE_MIN", "45"))
FOOT_CLV_STEAM_BLOCK_PCT = float(os.environ.get("FOOT_CLV_STEAM_BLOCK_PCT", "0.025"))
FOOT_CLV_RULES_FILE = Path(os.environ.get("FOOT_CLV_RULES_FILE", str(ROOT / "foot_clv" / "data" / "clv_rules.json")))
FOOT_CLV_DB = Path(os.environ.get("FOOT_CLV_DB", str(ROOT / "foot_clv_paper.db")))
FOOT_CLV_CSV = Path(os.environ.get("FOOT_CLV_CSV", str(ROOT / "historique_clv.csv")))
FOOT_CLV_STEAM_FILE = Path(os.environ.get("FOOT_CLV_STEAM_FILE", str(ROOT / "foot_clv_odds_history.json")))
FOOT_CLV_SLEEP_SEC = int(os.environ.get("FOOT_CLV_SLEEP_SEC", "300"))


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def init_db() -> sqlite3.Connection:
    con = sqlite3.connect(str(FOOT_CLV_DB))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS paris_clv (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT,
            ligue_id INTEGER,
            ligue TEXT,
            market TEXT,
            equipe TEXT,
            handicap REAL,
            cote_prise REAL,
            mise REAL,
            score REAL,
            steam_move REAL,
            cote_cloture REAL DEFAULT 0,
            clv REAL,
            statut TEXT DEFAULT 'PENDING',
            equipe_dom TEXT,
            equipe_ext TEXT,
            kickoff TEXT,
            sport_key TEXT,
            dry_run INTEGER DEFAULT 1,
            created_at TEXT
        )
        """
    )
    con.commit()
    return con


def export_csv(con: sqlite3.Connection) -> None:
    import pandas as pd

    df = pd.read_sql_query("SELECT * FROM paris_clv ORDER BY id", con)
    if df.empty:
        return
    df.to_csv(FOOT_CLV_CSV, index=False, encoding="utf-8")


def telegram(msg: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"},
            timeout=15,
        )
    except Exception as e:
        log(f"Telegram error: {e}")


def fetch_odds(sport_key: str) -> list:
    if not API_ODDS_KEY:
        return []
    mkts = ",".join(sorted(FOOT_CLV_MARCHES)) or "spreads,totals"
    url = (
        f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
        f"?apiKey={API_ODDS_KEY}&regions=eu&markets={mkts}&oddsFormat=decimal"
    )
    try:
        r = requests.get(url, timeout=25)
        if r.status_code != 200:
            log(f"Odds API {sport_key}: HTTP {r.status_code}")
            return []
        data = r.json()
        return data if isinstance(data, list) else []
    except Exception as e:
        log(f"Odds API error {sport_key}: {e}")
        return []


def already_pending(con: sqlite3.Connection, event_id: str, market: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM paris_clv WHERE event_id=? AND market=? AND statut='PENDING' LIMIT 1",
        (event_id, market),
    ).fetchone()
    return row is not None


def insert_pick(con: sqlite3.Connection, row: dict) -> None:
    con.execute(
        """
        INSERT INTO paris_clv (
            event_id, ligue_id, ligue, market, equipe, handicap, cote_prise, mise, score,
            steam_move, equipe_dom, equipe_ext, kickoff, sport_key, dry_run, created_at, statut
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'PENDING')
        """,
        (
            row["event_id"], row["ligue_id"], row["ligue"], row["market"], row["equipe"],
            row["handicap"], row["cote_prise"], row["mise"], row["score"], row.get("steam_move"),
            row["equipe_dom"], row["equipe_ext"], row["kickoff"], row["sport_key"],
            1 if FOOT_CLV_DRY_RUN else 0, datetime.now(timezone.utc).isoformat(),
        ),
    )
    con.commit()
    export_csv(con)


async def tracker_cloture(session: aiohttp.ClientSession, con: sqlite3.Connection, rules_unused=None) -> int:
    """Met à jour cote_cloture / CLV pour PENDING proches du KO ou post-KO."""
    rows = con.execute(
        """
        SELECT id, event_id, sport_key, market, equipe, handicap, cote_prise, kickoff, equipe_dom, equipe_ext
        FROM paris_clv WHERE statut='PENDING' AND cote_cloture <= 1
        """
    ).fetchall()
    if not rows:
        return 0
    now = datetime.now(timezone.utc)
    updated = 0
    # Group by sport_key
    by_sport: dict[str, list] = {}
    for r in rows:
        by_sport.setdefault(r[2] or "", []).append(r)

    for sport_key, bets in by_sport.items():
        if not sport_key:
            continue
        events = fetch_odds(sport_key)
        by_id = {e.get("id"): e for e in events if e.get("id")}
        for (pid, event_id, _sk, market, equipe, handicap, cote_prise, kickoff, eq_dom, eq_ext) in bets:
            mins = None
            if kickoff:
                try:
                    ko = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
                    mins = (ko - now).total_seconds() / 60.0
                except Exception:
                    pass
            # Ne finalise qu'à l'approche KO / après
            if mins is not None and mins > 90:
                continue
            ev = by_id.get(event_id)
            if not ev:
                continue
            pin = next((b for b in ev.get("bookmakers", []) if b.get("key") == "pinnacle"), None)
            if not pin:
                continue
            mkt = next((m for m in pin.get("markets", []) if m.get("key") == market), None)
            if not mkt:
                continue
            cote_c = None
            for o in mkt.get("outcomes", []):
                if abs(float(o.get("point", 0)) - float(handicap)) > 0.01:
                    continue
                nom = str(o.get("name", ""))
                if market == "totals":
                    if nom.lower() != str(equipe).lower():
                        continue
                else:
                    if nom.lower() in ("over", "under"):
                        continue
                    if nom != equipe and nom not in (eq_dom, eq_ext):
                        # fuzzy soft
                        if str(equipe).lower() not in nom.lower() and nom.lower() not in str(equipe).lower():
                            continue
                cote_c = float(o["price"])
                break
            if not cote_c or cote_c <= 1.0:
                continue
            clv = float(cote_prise) / cote_c - 1.0
            # Si KO passé de > 2h, marque TRACKED (résultat match non géré ici — focus CLV)
            statut = "PENDING"
            if mins is not None and mins < -120:
                statut = "CLV_DONE"
            con.execute(
                "UPDATE paris_clv SET cote_cloture=?, clv=?, statut=? WHERE id=?",
                (cote_c, clv, statut, pid),
            )
            updated += 1
    if updated:
        con.commit()
        export_csv(con)
    return updated


def _skip_clv(event_id, home, away, ligue, market, side, h, cote, edge_pct, raison, ko):
    if not skips_actif("FOOT_CLV"):
        return
    enregistrer_skip(
        FICHIER_SKIPS_FOOT_CLV,
        sport="FOOT_CLV",
        id_match=str(event_id),
        pari=f"{market}|{side}|{float(h):g}",
        raison=raison,
        cote_ref=cote,
        edge_pct=edge_pct,
        kickoff=ko.isoformat() if hasattr(ko, "isoformat") else str(ko or ""),
        exterieur=away,
        domicile=home,
        ligue=ligue,
        marche=market,
        handicap=h,
        selection=side,
        edge_min_pct=skips_edge_min_pct("FOOT_CLV"),
    )


def _maj_skips_foot_clv():
    """CLV des écartés. Pas de P&L match : le hunter ne règle pas les scores."""
    if not skips_actif("FOOT_CLV"):
        return
    # Close = dernière cote vue au scan ; gel après KO via statut CLV seulement.
    def _settle(row):
        if not kickoff_passe(row.get("Kickoff") or ""):
            return None
        # Pas de score : on clôture le suivi fictif sur la CLV déjà enregistrée.
        return {
            "statut": "PUSH_FICTIF",
            "resultat": "CLV_ONLY",
            "pl": "0.00",
        }

    # Ne pas écraser le P&L : le dashboard CLV hunter lit surtout CLV.
    # On laisse ECARTE ouvert pour le CLV, et on ne règle pas en PUSH.
    publier_skips(FICHIER_SKIPS_FOOT_CLV)


def scan_ligue(con: sqlite3.Connection, rules: dict, ligue_id: int) -> int:
    sport_key = LIGUE_ODDS_KEY.get(ligue_id)
    if not sport_key:
        return 0
    ligue_nom = LIGUE_NOMS.get(ligue_id, str(ligue_id))
    events = fetch_odds(sport_key)
    if not events:
        return 0
    now = datetime.now(timezone.utc)
    n_ok = 0
    for ev in events:
        try:
            commence = ev.get("commence_time")
            if not commence:
                continue
            ko = datetime.fromisoformat(commence.replace("Z", "+00:00"))
            hrs = (ko - now).total_seconds() / 3600.0
            if not (FOOT_CLV_SCAN_HEURES_MIN <= hrs <= FOOT_CLV_SCAN_HEURES_MAX):
                continue
            home = ev.get("home_team") or ""
            away = ev.get("away_team") or ""
            event_id = ev.get("id") or ""
            pin = next((b for b in ev.get("bookmakers", []) if b.get("key") == "pinnacle"), None)
            if not pin:
                continue
            for mkt in pin.get("markets", []):
                market = mkt.get("key")
                if market not in FOOT_CLV_MARCHES:
                    continue
                if already_pending(con, event_id, market):
                    continue
                best = None
                for o in mkt.get("outcomes", []) or []:
                    try:
                        cote = float(o["price"])
                        h = float(o.get("point", 0))
                        side = str(o.get("name", ""))
                    except Exception:
                        continue
                    if cote < FOOT_CLV_COTE_MIN or cote > FOOT_CLV_COTE_MAX:
                        _skip_clv(event_id, home, away, ligue_nom, market, side, h, cote, None, "COTE_HORS_BANDE", ko)
                        continue
                    # snapshots steam
                    steam_move = None
                    steam_avec = False
                    if FOOT_CLV_STEAM_ACTIF:
                        record_snapshot(
                            event_id, market, side, h, cote, path=FOOT_CLV_STEAM_FILE
                        )
                        st = evaluate_steam(
                            event_id, market, side, h, cote,
                            path=FOOT_CLV_STEAM_FILE,
                            min_age_min=FOOT_CLV_STEAM_MIN_AGE_MIN,
                        )
                        if st.get("ok"):
                            steam_move = st["move_pct"]
                            steam_avec = bool(st.get("avec_nous"))
                            if (
                                not steam_avec
                                and steam_move is not None
                                and steam_move >= FOOT_CLV_STEAM_BLOCK_PCT
                            ):
                                # cote a monté = move contre ce côté
                                _skip_clv(event_id, home, away, ligue_nom, market, side, h, cote, None, "STEAM", ko)
                                continue

                    # Override score_min from env into rules copy
                    rules_live = dict(rules)
                    params = dict(rules.get("params") or {})
                    params["score_min"] = FOOT_CLV_SCORE_MIN
                    params["cote_min"] = FOOT_CLV_COTE_MIN
                    params["cote_max"] = FOOT_CLV_COTE_MAX
                    rules_live["params"] = params

                    ok, score, raison = decide_live_candidate(
                        ligue_id=ligue_id,
                        market=market,
                        cote=cote,
                        h_val=h,
                        rules=rules_live,
                        steam_move_pct=steam_move,
                        steam_avec_nous=steam_avec,
                    )
                    if not ok:
                        score_pct = None if score != score else float(score) * 100.0
                        _skip_clv(
                            event_id, home, away, ligue_nom, market, side, h, cote,
                            score_pct, str(raison or "SCORE"), ko,
                        )
                        continue
                    cand = {
                        "score": score,
                        "raison": raison,
                        "cote": cote,
                        "h": h,
                        "side": side,
                        "steam_move": steam_move,
                    }
                    if best is None or score > best["score"]:
                        if best is not None:
                            _skip_clv(
                                event_id, home, away, ligue_nom, market, best["side"], best["h"],
                                best["cote"], float(best["score"]) * 100.0, "SELECTION", ko,
                            )
                        best = cand
                    else:
                        _skip_clv(
                            event_id, home, away, ligue_nom, market, side, h, cote,
                            float(score) * 100.0, "SELECTION", ko,
                        )
                if not best:
                    continue
                row = {
                    "event_id": event_id,
                    "ligue_id": ligue_id,
                    "ligue": f"{ligue_nom} [{market}]",
                    "market": market,
                    "equipe": best["side"],
                    "handicap": best["h"],
                    "cote_prise": best["cote"],
                    "mise": FOOT_CLV_FLAT_U,
                    "score": best["score"],
                    "steam_move": best.get("steam_move"),
                    "equipe_dom": home,
                    "equipe_ext": away,
                    "kickoff": ko.isoformat(),
                    "sport_key": sport_key,
                }
                insert_pick(con, row)
                skips_marquer_pris(
                    FICHIER_SKIPS_FOOT_CLV, "FOOT_CLV", str(event_id),
                    f"{market}|{best['side']}|{float(best['h']):g}",
                )
                n_ok += 1
                tag = "DRY" if FOOT_CLV_DRY_RUN else "LIVE"
                msg = (
                    f"🎯 *CLV hunter* [{tag}]\n"
                    f"{home} vs {away}\n"
                    f"`{market}` {best['side']} ({best['h']:+g}) @ {best['cote']:.3f}\n"
                    f"score={best['score']*100:+.2f}% | {best['raison']}\n"
                    f"H-{hrs:.1f}h | {ligue_nom}"
                )
                log(msg.replace("*", "").replace("`", ""))
                telegram(msg)
        except Exception as e:
            log(f"event skip: {e}")
    return n_ok


async def main_loop():
    if not API_ODDS_KEY:
        log("❌ API_ODDS_KEY manquante (env/common.env)")
        return
    if not FOOT_CLV_RULES_FILE.is_file():
        log(f"❌ Rules absentes : {FOOT_CLV_RULES_FILE} — lance `python -m foot_clv all`")
        return
    rules = load_rules(FOOT_CLV_RULES_FILE)
    # sync score min into rules
    params = dict(rules.get("params") or {})
    params["score_min"] = FOOT_CLV_SCORE_MIN
    params["cote_min"] = FOOT_CLV_COTE_MIN
    params["cote_max"] = FOOT_CLV_COTE_MAX
    rules["params"] = params

    con = init_db()
    ligues = rules.get("ligues_ok") or list(LIGUE_ODDS_KEY.keys())
    log(
        f"🚀 CLV hunter | dry={FOOT_CLV_DRY_RUN} | ligues={len(ligues)} | "
        f"cotes [{FOOT_CLV_COTE_MIN},{FOOT_CLV_COTE_MAX}] | score_min={FOOT_CLV_SCORE_MIN}"
    )
    telegram(
        f"🚀 *CLV hunter démarré* (dry={FOOT_CLV_DRY_RUN})\n"
        f"Ligues poche : {len(ligues)} | flat {FOOT_CLV_FLAT_U}u"
    )

    while True:
        try:
            total = 0
            for lid in ligues:
                total += scan_ligue(con, rules, int(lid))
                await asyncio.sleep(1.2)
            async with aiohttp.ClientSession() as session:
                n_tr = await tracker_cloture(session, con)
            _maj_skips_foot_clv()
            log(f"Cycle OK — nouveaux={total} | CLV maj={n_tr}")
        except Exception as e:
            log(f"Cycle error: {e}")
        await asyncio.sleep(FOOT_CLV_SLEEP_SEC)


if __name__ == "__main__":
    asyncio.run(main_loop())
