"""Message Telegram NBA : contexte du pari, sans envoi réseau."""
from __future__ import annotations

import nba_sniper as nba


def _msg_spread(**extra):
    kwargs = dict(
        ext="NOP",
        dom="TOR",
        vraie_cote_pari=1.74,
        investissement={"edge": 6.75, "pct_bankroll": 2.0, "mise": 13.97},
        type_pari="NOP +4.5",
        dry_run=True,
        cote_pinnacle=1.93,
        marche="SPREAD",
        date_utc="2026-12-29T00:40:00Z",
        mu_ext=115.03,
        mu_dom=111.22,
        b2b_ext=False,
        b2b_dom=False,
        lineups_confirmes=True,
        absences="TOR:Scottie Barnes(OUT,0.8);TOR:Kawhi Leonard(OUT,4.4)",
        impact_abs_ext=3.64,
        impact_abs_dom=-5.2,
        ligne_spread=-4.5,
        ligne_total=223.5,
        move_pct=-0.0203,
    )
    kwargs.update(extra)
    return nba.construire_message_alerte_nba(**kwargs)


def test_message_spread_nop():
    msg = _msg_spread()
    assert "DRY RUN" in msg
    assert "NOP @ TOR" in msg
    assert "Tip : 29/12 01:40 Paris" in msg
    assert "Marché : Handicap asiatique" in msg
    assert "PARIER NOP +4.5" in msg
    assert "Pinnacle : 1.93" in msg
    assert "True Odds : 1.74" in msg
    assert "Modèle 57.5% vs cote prise 51.8%" in msg
    assert "Score projeté : NOP 115.0 – TOR 111.2" in msg
    assert "Écart projeté : NOP +3.8 | ligne +4.5" in msg
    assert "Edge : +6.75%" in msg
    assert "B2B : NOP NON | TOR NON" in msg
    assert "Lineups : confirmés" in msg
    assert "Absences : TOR Barnes, Leonard" in msg
    assert "Impact absences : NOP +3.6 | TOR -5.2" in msg
    assert "Move : -2.0%" in msg
    assert "2.0% bankroll (plafond)" in msg
    assert "MISE : 13.97 €" in msg
    assert "journal écrit, pas de mise réelle" in msg
    assert "ML" not in msg
    assert "histogram" not in msg.lower()


def test_message_total_gsw():
    msg = nba.construire_message_alerte_nba(
        "GSW", "PHX", 1.79,
        {"edge": 5.4, "pct_bankroll": 2.0, "mise": 13.97},
        "OVER 219.5",
        dry_run=True,
        cote_pinnacle=1.93,
        marche="TOTAL",
        date_utc="2026-12-29T02:00:00Z",
        mu_ext=111.25,
        mu_dom=115.96,
        b2b_ext=True,
        b2b_dom=False,
        lineups_confirmes=True,
        absences=(
            "PHX:Dillon Brooks(OUT,1.5);PHX:Mark Williams(OUT,0.7);"
            "GSW:Stephen Curry(OUT,1.6);GSW:Moses Moody(OUT,0.8)"
        ),
        impact_abs_ext=-0.83,
        impact_abs_dom=-0.51,
        ligne_spread=-9.0,
        ligne_total=219.5,
        move_pct=-0.0052,
    )
    assert "Marché : Total (O/U)" in msg
    assert "PARIER OVER 219.5" in msg
    assert "Pinnacle : 1.93" in msg
    assert "Total projeté : 227.2 | ligne 219.5 | OVER" in msg
    assert "B2B : GSW OUI | PHX NON" in msg
    assert "Absences : PHX Brooks, Williams ; GSW Curry, Moody" in msg
    assert "Écart projeté" not in msg
    assert "DRY RUN" in msg


def test_underscore_ne_casse_pas_le_texte():
    msg = _msg_spread(absences="TOR:Scottie_Barnes(OUT,0.8)")
    assert "Scottie_Barnes" in msg or "Barnes" in msg
    assert "Scottie_Barnes" in msg
    # Message brut : pas de parse_mode Markdown, l'underscore reste du texte.
    assert "_" in msg


def test_valeurs_manquantes_et_move_absent():
    msg = nba.construire_message_alerte_nba(
        "NOP", "TOR", None, {}, "NOP +4.5", dry_run=False,
    )
    assert "DRY RUN" not in msg
    assert "Pinnacle : n/d" in msg
    assert "True Odds : n/d" in msg
    assert "Tip : n/d" in msg
    assert "Score projeté : NOP n/d – TOR n/d" in msg
    assert "Move :" not in msg
    assert "Absences : n/d" in msg


def test_sans_absence():
    msg = _msg_spread(absences="", move_pct=None)
    assert "Absences : aucune" in msg
    assert "Move :" not in msg
