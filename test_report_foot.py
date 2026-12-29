#!/usr/bin/env python3
"""Décision d'annulation d'un pari foot quand le match est reporté."""
from sniper_bot_foot import pari_invalide_si_report


def test_pst_annule_meme_si_date_inchangee():
    assert pari_invalide_si_report(
        "PST", "2026-12-06T15:45:00+00:00", "2026-12-06T15:45:00+00:00", seuil_h=12,
    )


def test_kickoff_decale_de_plusieurs_jours_annule():
    assert pari_invalide_si_report(
        "NS", "2026-11-08T15:30:00+00:00", "2027-01-04T20:15:00+00:00", seuil_h=12,
    )


def test_kickoff_decale_de_deux_heures_conserve():
    assert not pari_invalide_si_report(
        "NS", "2026-12-28T18:00:00+00:00", "2026-12-28T20:00:00+00:00", seuil_h=12,
    )


def test_match_ns_a_la_date_prevue_conserve():
    assert not pari_invalide_si_report(
        "NS", "2026-12-28T18:00:00+00:00", "2026-12-28T18:00:00+00:00", seuil_h=12,
    )


if __name__ == "__main__":
    test_pst_annule_meme_si_date_inchangee()
    test_kickoff_decale_de_plusieurs_jours_annule()
    test_kickoff_decale_de_deux_heures_conserve()
    test_match_ns_a_la_date_prevue_conserve()
    print("ok")
