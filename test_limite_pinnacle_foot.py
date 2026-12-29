#!/usr/bin/env python3
"""Limite Pinnacle : snapshots live et reconstruction a la prise."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import aiosqlite
import pandas as pd

import bilan_foot_modele as bilan
import sniper_bot_foot as bot


def test_limite_seule_declenche_un_snapshot():
    dernier = bot.etat_snapshot(2.5, 1.90, 300)
    assert bot.snapshot_doit_etre_ecrit(dernier, 2.5, 1.90, 500)
    assert not bot.snapshot_doit_etre_ecrit(dernier, 2.5, 1.90, 300)
    assert bot.snapshot_doit_etre_ecrit(None, 2.5, 1.90, 300)
    assert bot.limite_pinnacle(None) is None
    assert bot.limite_pinnacle(0) is None
    assert bot.limite_pinnacle("225") == 225.0


def _journal_pari(**kwargs) -> pd.DataFrame:
    row = {
        "Version_Modele": "v26-test",
        "Event_ID": "evt1",
        "Marche": "totals",
        "Equipe": "Over",
        "Handicap": 2.5,
        "Date": "2026-12-21T18:00:00+00:00",
        "Kickoff": "2026-12-21T20:00:00+00:00",
        "Cote_Prise": 1.90,
        "Cote_Cloture": 1.85,
        "Cote_Ouverture": 1.95,
        "Ligne_Changee": 0,
        "Ligue": "Eredivisie [totals]",
        "Heures_Avant_KO": 2.0,
        "Edge": 0.06,
        "Prob_Modele": 0.55,
        "P_Novig_Prise": 0.52,
        "CLV": 0.02,
        "CLV_Novig": -0.01,
        "Lambda_Dom": 1.6,
        "Lambda_Ext": 1.4,
        "Equipe_Dom": "Twente",
        "Statut": "PENDING",
        "Mise": 1.0,
        "Profit_Unites": 0.0,
    }
    row.update(kwargs)
    return pd.DataFrame([row])


def _snap(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_limite_prise_dernier_snapshot_avant_prise():
    snap = _snap([
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.95, "Ts": "2026-12-21T12:00:00+00:00",
            "Limite_Pinnacle": 225,
        },
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.90, "Ts": "2026-12-21T17:50:00+00:00",
            "Limite_Pinnacle": 300,
        },
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.85, "Ts": "2026-12-21T18:10:00+00:00",
            "Limite_Pinnacle": 500,
        },
    ])
    d = bilan.enrichir(_journal_pari(), snap)
    r = d.iloc[0]
    assert r["limite_ouverture"] == 225
    assert r["limite_prise"] == 300
    assert r["limite_cloture"] == 500
    assert bool(r["limite_connue"]) is True
    assert r["bande_limite"] == "<500"


def test_snapshot_apres_prise_ignore_pour_limite_prise():
    snap = _snap([
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.95, "Ts": "2026-12-21T17:00:00+00:00",
            "Limite_Pinnacle": 225,
        },
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.88, "Ts": "2026-12-21T18:30:00+00:00",
            "Limite_Pinnacle": 1000,
        },
    ])
    d = bilan.enrichir(_journal_pari(), snap)
    assert d.iloc[0]["limite_prise"] == 225
    assert d.iloc[0]["limite_cloture"] == 1000


def test_csv_sans_colonne_limite_reste_inconnu():
    snap = _snap([
        {
            "Event_ID": "evt1", "Marche": "totals", "Selection": "Over",
            "Ligne": 2.5, "Cote": 1.95, "Ts": "2026-12-21T17:00:00+00:00",
        },
    ])
    d = bilan.enrichir(_journal_pari(), snap)
    r = d.iloc[0]
    assert bool(r["limite_connue"]) is False
    assert pd.isna(r["limite_prise"])
    assert r["bande_limite"] == "inconnue"
    tabs = bilan.tableaux(d)
    assert "liquidite" in tabs
    assert tabs["ligue"].iloc[0]["n limite"] == 0


async def _prep_db():
    conn = await aiosqlite.connect(":memory:")
    await conn.execute(
        """CREATE TABLE odds_events
           (event_id TEXT PRIMARY KEY, sport_key TEXT, ligue_id INTEGER,
            ligue TEXT, home TEXT, away TEXT, kickoff TEXT,
            first_seen TEXT, last_seen TEXT)"""
    )
    await conn.execute(
        """CREATE TABLE odds_snapshots
           (event_id TEXT, ligue_id INTEGER, market TEXT, selection TEXT,
            line REAL, price REAL, ts TEXT, heures_avant_ko REAL,
            is_opening INTEGER DEFAULT 0, bet_limit REAL DEFAULT NULL)"""
    )
    await conn.commit()
    bot.db_conn = conn
    bot.db_lock = asyncio.Lock()
    bot._SNAP_DERNIER.clear()
    bot._SNAP_EVENTS_VUS.clear()
    bot._SNAP_CHARGE = False
    return conn


def _payload(limit, price=1.90, line=2.5):
    ko = (datetime.now(timezone.utc) + timedelta(hours=8)).isoformat()
    return [{
        "id": "evt-live",
        "commence_time": ko,
        "home_team": "Twente",
        "away_team": "Fortuna",
        "bookmakers": [{
            "key": "pinnacle",
            "markets": [{
                "key": "totals",
                "outcomes": [
                    {"name": "Over", "point": line, "price": price, "bet_limit": limit},
                    {"name": "Under", "point": line, "price": 1.95, "bet_limit": limit},
                ],
            }],
        }],
    }]


async def test_snapshot_live_ecrit_seulement_si_changement():
    conn = await _prep_db()
    ligue = {"key": "soccer_netherlands_eredivisie", "id": 88, "nom": "Eredivisie"}
    n1 = await bot.enregistrer_snapshots_ligue(ligue, _payload(225))
    n2 = await bot.enregistrer_snapshots_ligue(ligue, _payload(225))
    n3 = await bot.enregistrer_snapshots_ligue(ligue, _payload(300))
    assert n1 == 2
    assert n2 == 0
    assert n3 == 2
    async with conn.execute(
        "SELECT selection, price, bet_limit, is_opening FROM odds_snapshots ORDER BY ts, selection"
    ) as cur:
        rows = await cur.fetchall()
    overs = [r for r in rows if r[0] == "Over"]
    assert len(overs) == 2
    assert overs[0][2] == 225
    assert overs[1][1] == 1.90
    assert overs[1][2] == 300
    assert overs[0][3] == 1
    assert overs[1][3] == 0
    await conn.close()


async def test_steam_ignore_snapshot_limite_seule():
    conn = await _prep_db()
    now = datetime.now(timezone.utc)
    t0 = (now - timedelta(hours=7)).isoformat()
    t1 = (now - timedelta(minutes=10)).isoformat()
    await conn.executemany(
        """INSERT INTO odds_snapshots
           (event_id, ligue_id, market, selection, line, price, ts, heures_avant_ko, is_opening, bet_limit)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        [
            ("evt-steam", 88, "totals", "Over", 2.5, 1.90, t0, 8.0, 1, 225),
            ("evt-steam", 88, "totals", "Over", 2.5, 1.90, t1, 1.0, 0, 500),
        ],
    )
    await conn.commit()
    steam = await bot.evaluer_steam("evt-steam", "totals", "Over", 2.5, 1.90)
    assert steam["move_pct"] == 0.0
    assert steam["contre_nous"] is False
    assert steam["block"] is False
    steam_bouge = await bot.evaluer_steam("evt-steam", "totals", "Over", 2.5, 1.80)
    assert steam_bouge["move_pct"] != 0.0
    await conn.close()


def main() -> None:
    test_limite_seule_declenche_un_snapshot()
    test_limite_prise_dernier_snapshot_avant_prise()
    test_snapshot_apres_prise_ignore_pour_limite_prise()
    test_csv_sans_colonne_limite_reste_inconnu()
    asyncio.run(test_snapshot_live_ecrit_seulement_si_changement())
    asyncio.run(test_steam_ignore_snapshot_limite_seule())
    print("ok")


if __name__ == "__main__":
    main()
