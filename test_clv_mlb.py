#!/usr/bin/env python3
"""Tests matching / CLV / journal MLB, hors ligne (lancer : python test_clv_mlb.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from mlb_clv import (
    actualiser_journal,
    ajouter_ligne,
    calculer_cloture,
    extraire_marches,
    lire_journal,
    meme_equipe,
    mu_implicite,
    p_over_sans_push,
    parser_evenements,
    tickets_proches,
    trouver_evenement,
)

ROOT = Path(__file__).resolve().parent
NOW = datetime(2027, 5, 10, 22, 0, tzinfo=timezone.utc)
HOME, AWAY = "St. Louis Cardinals", "Chicago Cubs"


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _marches(suffixe="", line=8.5, over=1.95, under=1.95, dom=1.80, ext=2.15):
    return [
        {"key": f"h2h{suffixe}", "outcomes": [{"name": HOME, "price": dom}, {"name": AWAY, "price": ext}]},
        {"key": f"totals{suffixe}", "outcomes": [
            {"name": "Over", "price": over, "point": line}, {"name": "Under", "price": under, "point": line}]},
    ]


def _event(eid, commence, **kw):
    return {"id": eid, "home_team": HOME, "away_team": AWAY, "commence_time": _iso(commence),
            "bookmakers": [{"key": "pinnacle", "markets": _marches(**kw)}]}


def _ticket(pari, cote, kickoff, **kw):
    return {"GameID": 1, "Date": "2027-05-10", "Match": f"{AWAY} @ {HOME}", "Pari": pari, "Cote": cote,
            "Edge": "6.0%", "Mise": 1.0, "Result": "En attente", "Cote_Fermeture": cote,
            "CLV_Fermeture": 0.0, "CLV_OK": "NON", "Kickoff": _iso(kickoff), **kw}


def test_noms_equipes():
    assert meme_equipe("St. Louis Cardinals", "St Louis Cardinals")
    assert meme_equipe("Athletics", "Oakland Athletics")
    assert not meme_equipe("Chicago Cubs", "Chicago White Sox")
    assert not meme_equipe("", "Chicago Cubs")


def test_evenement_du_jour_pas_du_lendemain():
    ko = NOW + timedelta(hours=1)
    ev = parser_evenements([_event("jour", ko), _event("demain", ko + timedelta(days=1), dom=1.40)])
    assert trouver_evenement(ev, HOME, AWAY, _iso(ko))["id"] == "jour"
    assert trouver_evenement(ev[1:], HOME, AWAY, _iso(ko)) is None


def test_doubleheader():
    ko = NOW + timedelta(hours=1)
    ev = parser_evenements([_event("g1", ko), _event("g2", ko + timedelta(hours=5))])
    assert trouver_evenement(ev, HOME, AWAY, ko + timedelta(hours=5, minutes=5))["id"] == "g2"


def test_clv_meme_ligne():
    m = extraire_marches([{"key": "pinnacle", "markets": _marches(over=1.90, under=2.00)}])
    c = calculer_cloture("OVER 8.5", 2.00, m, HOME, AWAY)
    assert c["Cote_Fermeture"] == 1.90 and c["CLV_Fermeture"] == 5.26
    assert 0 < c["CLV_Novig"] < c["CLV_Fermeture"]  # la marge est retirée


def test_clv_ligne_bougee():
    """OVER 8.5 pris à 1.95, clôture 9.5 à 1.95 : même cote, mais un vrai gain de ligne."""
    m = extraire_marches([{"key": "pinnacle", "markets": _marches(line=9.5)}])
    over = calculer_cloture("OVER 8.5", 1.95, m, HOME, AWAY)
    under = calculer_cloture("UNDER 8.5", 1.95, m, HOME, AWAY)
    assert over["CLV_Fermeture"] > 10 and under["CLV_Fermeture"] < -10
    assert over["Ligne_Fermeture"] == 9.5 and over["Cote_Fermeture_Brute"] == 1.95
    assert abs(over["P_Close_Novig"] + under["P_Close_Novig"] - 1) < 1e-3


def test_mu_implicite_aller_retour():
    for line in (4.5, 5.0, 8.0, 8.5):
        for p in (0.42, 0.5, 0.58):
            assert abs(p_over_sans_push(mu_implicite(p, line), line) - p) < 1e-6


def test_clv_moneyline_et_f5():
    m = extraire_marches([{"key": "pinnacle", "markets": _marches("_1st_5_innings")}], "_1st_5_innings")
    assert calculer_cloture(f"F5 {HOME}", 1.90, m, HOME, AWAY)["Cote_Fermeture"] == 1.80
    assert calculer_cloture(f"F5 {AWAY}", 2.20, m, HOME, AWAY)["Cote_Fermeture"] == 2.15
    assert calculer_cloture("F5 OVER 4.5", 1.9, None, HOME, AWAY) is None


def test_journal_ancien_entete():
    """Un journal à l'ancien en-tête ne doit pas se décaler quand on ajoute des colonnes."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "j.csv")
        pd.DataFrame([{"GameID": 7, "Pari": "OVER 8.5", "Result": "En attente"}]).to_csv(p, index=False)
        ajouter_ligne(p, {"GameID": 8, "Kickoff": "2027-05-10T23:00:00Z", "Pari": "UNDER 9.0", "Result": "En attente"})
        df = lire_journal(p)
        assert list(df["GameID"]) == [7, 8] and list(df["Pari"]) == ["OVER 8.5", "UNDER 9.0"]
        assert df.at[1, "Kickoff"] == "2027-05-10T23:00:00Z" and pd.isna(df.at[0, "Kickoff"])


def test_cycle_cloture():
    """Relevé lointain = NON, relevé proche = OUI même si la cote n'a pas bougé, match commencé = figé."""
    ko = NOW + timedelta(hours=2)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "j.csv")
        ajouter_ligne(p, _ticket("F5 OVER 4.5", 1.95, ko))
        appels = []

        def f5(eid):
            appels.append(eid)
            return extraire_marches(
                [{"key": "pinnacle", "markets": _marches("_1st_5_innings", line=4.5)}], "_1st_5_innings")

        ev = parser_evenements([_event("e", ko)])
        assert actualiser_journal(p, ev, f5, NOW)["maj"] == 1
        assert lire_journal(p).at[0, "CLV_OK"] == "NON"

        proche = ko - timedelta(minutes=8)
        assert tickets_proches(p, NOW, 20) == 0 and tickets_proches(p, proche, 20) == 1
        actualiser_journal(p, ev, f5, proche, fenetre_min=20)
        r = lire_journal(p).iloc[0]
        assert r["CLV_OK"] == "OUI" and r["CLV_Fermeture"] == 0 and r["Close_Min_Avant"] == 8

        n = len(appels)
        st = actualiser_journal(p, ev, lambda e: (_ for _ in ()).throw(AssertionError), ko + timedelta(minutes=5))
        assert st["commence"] == 1 and len(appels) == n and lire_journal(p).at[0, "CLV_OK"] == "OUI"


class _Rep:
    status_code = 200

    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d


def test_cycle_complet_du_bot():
    """run_v21_god_mode puis snapshot de clôture, API et Telegram simulés."""
    if not (ROOT / "sniper_mlb_v11_god_mode.py").is_file():
        print("     (sniper absent : test sauté)")
        return
    now = datetime.now(timezone.utc)
    ko = now + timedelta(minutes=70)
    noms = [f"JOUEUR {i}" for i in range(9)]
    joueurs = {f"ID{i}": {"person": {"fullName": n}} for i, n in enumerate(noms)}
    equipe = {"battingOrder": list(range(9)), "players": joueurs}
    match = {"game_id": 99, "home_name": HOME, "away_name": AWAY, "home_id": 1, "away_id": 2,
             "game_datetime": _iso(ko), "status": "Pre-Game",
             "home_probable_pitcher": "Ace Un", "away_probable_pitcher": "Inconnu Deux"}
    api = types.ModuleType("statsapi")
    api.schedule = lambda **kw: [match] if kw.get("date") == now.strftime("%Y-%m-%d") else []
    api.lookup_team = lambda n: [{"id": 1}]
    api.boxscore_data = lambda g: {}
    api.get = lambda *a, **k: {"teams": {"home": equipe, "away": equipe}}
    anciens = {m: sys.modules.get(m) for m in ("statsapi", "pytz")}
    sys.modules["statsapi"] = api
    sys.modules.setdefault("pytz", types.ModuleType("pytz"))
    cwd = os.getcwd()
    try:
        import sniper_mlb_v11_god_mode as bot

        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            Path("pitching_data.json").write_text(json.dumps(
                [{"Name": "Ace Un", "SIERA": 3.0, "GS": 20, "Throws": "R", "Team": "STL"}]), encoding="utf-8")
            for f in ("players_vs_LHP.csv", "players_vs_RHP.csv"):
                pd.DataFrame({"Name": noms, "wRC+": [100] * 9, "PA": [50] * 9}).to_csv(f, index=False)
            bot.FICHIER_FG, bot.FICHIER_F5 = os.path.join(d, "fg.csv"), os.path.join(d, "f5.csv")
            bot.FICHIERS_HISTORIQUE = [bot.FICHIER_FG, bot.FICHIER_F5]
            bot.FICHIER_SKIPS_MLB = os.path.join(d, "skips.csv")
            bot.FICHIER_EVAL_MLB = os.path.join(d, "eval.csv")
            bot.publier_skips = lambda p: None
            bot.publier_evaluations = lambda p: None
            bot.send_telegram = lambda *a, **k: None
            bot.get_weather_impact = lambda *a: 1.0
            bot.MIN_EDGE, bot.MAX_EDGE_FG, bot.MAX_EDGE_F5 = -1.0, 0.0, 0.0
            urls, demain = [], _event("demain", ko + timedelta(days=1), dom=1.30, ext=3.60)
            f5 = {"line": 4.5, "dom": 1.85, "ext": 2.05}

            def _get(url, **kw):
                urls.append(url)
                if "/events/" in url:
                    return _Rep({"bookmakers": [{"key": "pinnacle", "markets": _marches("_1st_5_innings", **f5)}]})
                return _Rep([_event("jour", ko), demain])

            bot.requests = types.SimpleNamespace(get=_get, post=lambda *a, **k: None)
            bot.run_v21_god_mode()
            fg, j5 = lire_journal(bot.FICHIER_FG), lire_journal(bot.FICHIER_F5)
            assert len(fg) >= 1 and len(j5) >= 1, (len(fg), len(j5))
            assert set(fg["Cote"]) <= {1.80, 2.15, 1.95}  # jamais la cote du lendemain
            for col in ("Mu_Utilise", "P_Brute", "P_Modele", "P_Novig", "Edge_Novig", "Park", "SP_Dom", "Lineup_Dom", "Kickoff"):
                assert fg[col].notna().all() and j5[col].notna().all(), col
            for journal in (fg, j5):
                edge = journal["Edge"].astype(str).str.replace("%", "", regex=False).astype(float) / 100.0
                p_pari = edge + 1.0 / journal["Cote"].astype(float)
                assert ((journal["P_Modele"].astype(float) - p_pari).abs() < 0.015).all()
            assert (fg["SP_Inconnus"] == 1).all()
            assert sum("/events/" in u for u in urls) == 1  # cache F5 : un seul appel

            # Équipe à domicile « St. » : la proba domicile doit aller au bon côté
            ml5 = j5[~j5["Pari"].str.contains("OVER|UNDER")]
            for _, r in ml5.iterrows():
                assert r["Cote"] == (1.85 if "Louis" in r["Pari"] else 2.05)

            # Snapshot : rien à 70 min, relevé à 10 min
            n = len(urls)
            bot.snapshot_cloture()
            assert len(urls) == n
            ko2 = datetime.now(timezone.utc) + timedelta(minutes=10)
            for p in bot.FICHIERS_HISTORIQUE:
                df = lire_journal(p)
                df["Kickoff"] = _iso(ko2)
                df.to_csv(p, index=False)
            ko = ko2
            bot.snapshot_cloture()
            for p in bot.FICHIERS_HISTORIQUE:
                df = lire_journal(p)
                assert (df["CLV_OK"] == "OUI").all() and df["CLV_Novig"].notna().all()
            os.chdir(cwd)
    finally:
        os.chdir(cwd)
        for m, v in anciens.items():
            if v is None:
                sys.modules.pop(m, None)
            else:
                sys.modules[m] = v


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    ko = 0
    for nom, f in tests:
        try:
            f()
            print(f"OK   {nom}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            ko += 1
            print(f"FAIL {nom}: {e!r}")
    print(f"{len(tests) - ko}/{len(tests)} tests OK")
    return 1 if ko else 0


if __name__ == "__main__":
    sys.exit(main())
