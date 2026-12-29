"""
Proxies / features prédictifs de CLV > 0 au KO.

Disponibilité :
  BT  = calculable offline (bt_odds_h24 + bt_odds_cloture + fixtures)
  LIVE = calculable au moment de la prise (Odds API + snapshots steam)
"""
from __future__ import annotations

from dataclasses import dataclass

# Ligues sniper foot (id API-Football) — tier marché (sharpness)
# Top = closing très efficient ; Niche = plus de mouvement résiduel potentiel
LIGUE_TIER: dict[int, str] = {
    39: "Top", 140: "Top", 78: "Top", 135: "Top", 61: "Top",
    88: "Mid", 94: "Mid", 40: "Mid", 136: "Mid", 141: "Mid", 62: "Mid", 79: "Mid",
    253: "Niche", 203: "Niche", 113: "Niche", 71: "Niche", 103: "Niche",
    144: "Niche", 207: "Niche", 218: "Niche", 119: "Niche", 179: "Niche",
    106: "Niche", 307: "Niche",
}

LIGUE_NOMS: dict[int, str] = {
    140: "La Liga", 78: "Bundesliga", 88: "Eredivisie", 135: "Serie A",
    94: "Primeira Liga", 203: "Süper Lig", 113: "Allsvenskan", 71: "Série A Brésil",
    61: "Ligue 1", 141: "LaLiga 2", 39: "Premier League", 40: "Championship",
    253: "MLS", 103: "Eliteserien", 144: "Jupiler Pro", 136: "Serie B",
    207: "Super League", 218: "Bundesliga AT", 119: "Superliga", 179: "Premiership",
    106: "Ekstraklasa", 62: "Ligue 2", 79: "Bundesliga 2", 307: "Pro League",
}

# Odds API keys (live) — alignés sniper_bot_foot.CHAMPIONNATS
LIGUE_ODDS_KEY: dict[int, str] = {
    140: "soccer_spain_la_liga",
    78: "soccer_germany_bundesliga",
    88: "soccer_netherlands_eredivisie",
    135: "soccer_italy_serie_a",
    94: "soccer_portugal_primeira_liga",
    203: "soccer_turkey_super_league",
    113: "soccer_sweden_allsvenskan",
    71: "soccer_brazil_campeonato",
    61: "soccer_france_ligue_one",
    141: "soccer_spain_segunda_division",
    39: "soccer_epl",
    40: "soccer_efl_champ",
    253: "soccer_usa_mls",
    103: "soccer_norway_eliteserien",
    144: "soccer_belgium_first_div",
    136: "soccer_italy_serie_b",
    207: "soccer_switzerland_superleague",
    218: "soccer_austria_bundesliga",
    119: "soccer_denmark_superliga",
    179: "soccer_spl",
    106: "soccer_poland_ekstraklasa",
    62: "soccer_france_ligue_two",
    79: "soccer_germany_bundesliga2",
    307: "soccer_saudi_arabia_pro_league",
}

COTE_BANDS = [
    (1.50, 1.70, "1.50-1.70"),
    (1.70, 1.90, "1.70-1.90"),
    (1.90, 2.10, "1.90-2.10"),
    (2.10, 2.40, "2.10-2.40"),
    (2.40, 3.50, "2.40-3.50"),
]

H_ABS_BANDS = [
    (0.0, 0.26, "0-0.25"),
    (0.26, 0.76, "0.5-0.75"),
    (1.0, 1.26, "1.0-1.25"),
    (1.26, 1.76, "1.5-1.75"),
    (1.76, 9.0, "2.0+"),
]


@dataclass(frozen=True)
class ProxySpec:
    name: str
    desc: str
    bt: bool
    live: bool


# Inventaire officiel des proxies (Phase 0)
PROXIES: list[ProxySpec] = [
    ProxySpec("cote", "Cote décimale à la prise", True, True),
    ProxySpec("market", "spreads | totals", True, True),
    ProxySpec("h_val", "Ligne AH ou totale", True, True),
    ProxySpec("h_abs", "|ligne|", True, True),
    ProxySpec("ligue_id", "Championnat", True, True),
    ProxySpec("tier", "Top / Mid / Niche (efficacité marché)", True, True),
    ProxySpec("dow", "Jour de semaine du KO (0=lun)", True, True),
    ProxySpec("saison", "Saison API", True, True),
    ProxySpec("partner_vig", "Marge 2-way no-vig à la prise (1/c1+1/c2-1)", True, True),
    ProxySpec("implied_p", "1/cote prise", True, True),
    ProxySpec("steam_move_pct", "Δ cote vs snapshot antérieur / cote ref", False, True),
    ProxySpec("steam_avec_nous", "Move déjà dans le sens du côté pris", False, True),
    ProxySpec("heures_avant_ko", "Timing de prise (H-X)", False, True),
    # Label uniquement — JAMAIS en feature
    ProxySpec("clv_ko", "LABEL cote_prise/cote_close - 1", True, True),
]


def cote_band(cote: float) -> str:
    for lo, hi, lab in COTE_BANDS:
        if lo <= cote < hi:
            return lab
    return "autre"


def h_abs_band(h_abs: float) -> str:
    for lo, hi, lab in H_ABS_BANDS:
        if lo <= h_abs < hi:
            return lab
    return "autre"


def tier_ligue(ligue_id: int | None) -> str:
    if ligue_id is None:
        return "Mid"
    return LIGUE_TIER.get(int(ligue_id), "Mid")


def inventaire_proxies_texte() -> str:
    lines = [
        "PROXIES CLV (foot_clv)",
        "=" * 60,
        f"{'name':<22} {'BT':>3} {'LIVE':>4}  description",
        "-" * 60,
    ]
    for p in PROXIES:
        lines.append(
            f"{p.name:<22} {'Y' if p.bt else 'N':>3} {'Y' if p.live else 'N':>4}  {p.desc}"
        )
    lines.append("")
    lines.append("Règle anti-fuite : cote_cloture / clv_ko ne sont JAMAIS des features.")
    return "\n".join(lines)
