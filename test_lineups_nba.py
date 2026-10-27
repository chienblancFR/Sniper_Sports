"""Tests gate lineups NBA (Rotowire expected/confirmed + ESPN)."""
from datetime import datetime, timedelta, timezone
from unittest import mock

import nba_sniper as sniper


SAMPLE_RW = """
<div class="lineup is-nba" data-lnum="1">
  <div class="lineup__abbr">BKN</div>
  <div class="lineup__abbr">BOS</div>
  <ul class="lineup__list is-visit">
    <li class="lineup__status is-expected"><div></div>Expected Lineup</li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">PG</div>
      <a title="Egor Demin" href="/x">Egor Demin</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">SG</div>
      <a title="Keon Ellis" href="/x">Keon Ellis</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">SF</div>
      <a title="Michael Porter" href="/x">M. Porter</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">PF</div>
      <a title="Julius Randle" href="/x">Julius Randle</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">C</div>
      <a title="DayRon Sharpe" href="/x">D. Sharpe</a></li>
  </ul>
  <ul class="lineup__list is-home">
    <li class="lineup__status is-confirmed"><div></div>Confirmed Lineup</li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">PG</div>
      <a title="Derrick White" href="/x">Derrick White</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">SG</div>
      <a title="Paul George" href="/x">Paul George</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">SF</div>
      <a title="Jayson Tatum" href="/x">Jayson Tatum</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">PF</div>
      <a title="Jordan Walsh" href="/x">Jordan Walsh</a></li>
    <li class="lineup__player is-pct-play-100"><div class="lineup__pos">C</div>
      <a title="Mitchell Robinson" href="/x">M. Robinson</a></li>
    <li class="lineup__player is-pct-play-0"><div class="lineup__pos">G</div>
      <a title="Devin Carter" href="/x">D. Carter</a>
      <span class="lineup__inj">Out</span></li>
  </ul>
  <div class="lineup__bottom"></div>
</div>
"""


def test_parse_rotowire_page():
    with mock.patch.object(sniper, "NBA_LINEUP_ROTOWIRE_ACTIF", True):
        with mock.patch.object(sniper, "_rotowire_lineups_cache", {"ts": 0.0, "by_match": {}}):
            fake = mock.Mock(status_code=200, text=SAMPLE_RW)
            with mock.patch.object(sniper.requests, "get", return_value=fake):
                by_m = sniper.fetch_rotowire_lineups_nba(force=True)
    assert ("BOS", "BKN") in by_m
    g = by_m[("BOS", "BKN")]
    assert g["status_away"] == "expected"
    assert g["status_home"] == "confirmed"
    assert len(g["starters_away"]) == 5
    assert len(g["starters_home"]) == 5
    assert any("Carter" in n for n, _ in g["outs_home"])


def test_gate_expected_dans_fenetre():
    tip = datetime.now(timezone.utc) + timedelta(hours=2)
    info = {
        "fetch_ok": True,
        "starters_home": 5,
        "starters_away": 5,
        "lineup_status": "expected",
        "injuries_fetched": True,
    }
    with mock.patch.object(sniper, "NBA_LINEUP_ACCEPT_EXPECTED", True):
        with mock.patch.object(sniper, "NBA_LINEUP_EXPECTED_MINUTES", 720):
            with mock.patch.object(sniper, "NBA_LINEUP_REQUIRE_STARTERS", True):
                assert sniper.lineups_sont_confirmes_nba(info, tip) is True
    tip_loin = datetime.now(timezone.utc) + timedelta(hours=14)
    with mock.patch.object(sniper, "NBA_LINEUP_ACCEPT_EXPECTED", True):
        with mock.patch.object(sniper, "NBA_LINEUP_EXPECTED_MINUTES", 720):
            with mock.patch.object(sniper, "NBA_LINEUP_REQUIRE_STARTERS", True):
                assert sniper.lineups_sont_confirmes_nba(info, tip_loin) is False


def test_gate_confirmed_immediat():
    tip = datetime.now(timezone.utc) + timedelta(hours=10)
    info = {
        "fetch_ok": True,
        "starters_home": 5,
        "starters_away": 5,
        "lineup_status": "confirmed",
    }
    assert sniper.lineups_sont_confirmes_nba(info, tip) is True


def test_merge_rotowire_espn():
    rw = {
        ("PHI", "CLE"): {
            "status_home": "expected",
            "status_away": "expected",
            "starters_home": ["A", "B", "C", "D", "E"],
            "starters_away": ["F", "G", "H", "I", "J"],
            "outs_home": [("Star Out", "Out")],
            "outs_away": [],
        }
    }
    espn = {
        "fetch_ok": True,
        "injuries_fetched": True,
        "starters_home": 0,
        "starters_away": 0,
        "absences": {"PHI": [], "CLE": []},
        "source": "espn",
        "lineup_status": "unknown",
    }
    with mock.patch.object(sniper, "fetch_espn_lineups_injuries_nba", return_value=espn):
        out = sniper.fetch_lineups_injuries_nba("PHI", "CLE", rotowire_cache=rw)
    assert out["lineup_status"] == "expected"
    assert out["starters_home"] == 5
    assert out["starters_away"] == 5
    assert any("Star" in n for n, *_ in out["absences"]["PHI"])


if __name__ == "__main__":
    for t in (
        test_parse_rotowire_page,
        test_gate_expected_dans_fenetre,
        test_gate_confirmed_immediat,
        test_merge_rotowire_espn,
    ):
        t()
        print("OK ", t.__name__)
    print("4 tests lineups NBA OK")
