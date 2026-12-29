"""
Stades MLB : nom d'équipe, parc, coordonnées, orientation, toit.

Facteurs de runs Baseball Savant :
- 29 parcs : moyenne 2024-2026
- Sutter Health Park : moyenne 2025-2026 (pas encore 3 saisons)
Las Vegas Ballpark n'a pas de facteur Savant. Ne pas y coller celui de Sacramento.
"""
from __future__ import annotations

import unicodedata

# toit : ouvert | retractable | fixe
# park None = facteur inconnu, le bot doit le journaliser et ne pas inventer un chiffre.
STADES = {
    15: {"nom": "Chase Field", "equipe": "Arizona Diamondbacks", "lat": 33.445302, "lon": -112.066687, "azimuth": 0.0, "toit": "retractable", "park": 1.06},
    4705: {"nom": "Truist Park", "equipe": "Atlanta Braves", "lat": 33.890672, "lon": -84.467641, "azimuth": 145.0, "toit": "ouvert", "park": 1.00},
    2: {"nom": "Oriole Park at Camden Yards", "equipe": "Baltimore Orioles", "lat": 39.283787, "lon": -76.621689, "azimuth": 31.0, "toit": "ouvert", "park": 1.04},
    3: {"nom": "Fenway Park", "equipe": "Boston Red Sox", "lat": 42.346456, "lon": -71.097441, "azimuth": 45.0, "toit": "ouvert", "park": 1.06},
    17: {"nom": "Wrigley Field", "equipe": "Chicago Cubs", "lat": 41.948171, "lon": -87.655503, "azimuth": 37.0, "toit": "ouvert", "park": 0.96},
    4: {"nom": "Rate Field", "equipe": "Chicago White Sox", "lat": 41.830000, "lon": -87.634167, "azimuth": 127.0, "toit": "ouvert", "park": 0.98},
    2602: {"nom": "Great American Ball Park", "equipe": "Cincinnati Reds", "lat": 39.097389, "lon": -84.506611, "azimuth": 122.0, "toit": "ouvert", "park": 1.02},
    5: {"nom": "Progressive Field", "equipe": "Cleveland Guardians", "lat": 41.495861, "lon": -81.685255, "azimuth": 0.0, "toit": "ouvert", "park": 0.96},
    19: {"nom": "Coors Field", "equipe": "Colorado Rockies", "lat": 39.756042, "lon": -104.994136, "azimuth": 4.0, "toit": "ouvert", "park": 1.25},
    2394: {"nom": "Comerica Park", "equipe": "Detroit Tigers", "lat": 42.339115, "lon": -83.048695, "azimuth": 150.0, "toit": "ouvert", "park": 1.00},
    2392: {"nom": "Daikin Park", "equipe": "Houston Astros", "lat": 29.756967, "lon": -95.355509, "azimuth": 343.0, "toit": "retractable", "park": 1.00},
    7: {"nom": "Kauffman Stadium", "equipe": "Kansas City Royals", "lat": 39.051567, "lon": -94.480483, "azimuth": 46.0, "toit": "ouvert", "park": 1.04},
    1: {"nom": "Angel Stadium", "equipe": "Los Angeles Angels", "lat": 33.800190, "lon": -117.882400, "azimuth": 43.61, "toit": "ouvert", "park": 0.98},
    22: {"nom": "UNIQLO Field at Dodger Stadium", "equipe": "Los Angeles Dodgers", "lat": 34.073680, "lon": -118.240530, "azimuth": 26.0, "toit": "ouvert", "park": 1.02},
    4169: {"nom": "loanDepot park", "equipe": "Miami Marlins", "lat": 25.777962, "lon": -80.219518, "azimuth": 128.0, "toit": "retractable", "park": 1.00},
    32: {"nom": "American Family Field", "equipe": "Milwaukee Brewers", "lat": 43.028380, "lon": -87.970990, "azimuth": 129.0, "toit": "retractable", "park": 0.96},
    3312: {"nom": "Target Field", "equipe": "Minnesota Twins", "lat": 44.981829, "lon": -93.277891, "azimuth": 129.0, "toit": "ouvert", "park": 1.06},
    3289: {"nom": "Citi Field", "equipe": "New York Mets", "lat": 40.757530, "lon": -73.845592, "azimuth": 13.0, "toit": "ouvert", "park": 0.98},
    3313: {"nom": "Yankee Stadium", "equipe": "New York Yankees", "lat": 40.829195, "lon": -73.926498, "azimuth": 75.0, "toit": "ouvert", "park": 1.02},
    2529: {"nom": "Sutter Health Park", "equipe": "Athletics", "lat": 38.579940, "lon": -121.512460, "azimuth": 46.0, "toit": "ouvert", "park": 1.23},
    5355: {"nom": "Las Vegas Ballpark", "equipe": "Athletics", "lat": 36.152607, "lon": -115.329888, "azimuth": None, "toit": "ouvert", "park": None},
    2681: {"nom": "Citizens Bank Park", "equipe": "Philadelphia Phillies", "lat": 39.905391, "lon": -75.167170, "azimuth": 9.0, "toit": "ouvert", "park": 1.04},
    31: {"nom": "PNC Park", "equipe": "Pittsburgh Pirates", "lat": 40.446904, "lon": -80.005753, "azimuth": 116.0, "toit": "ouvert", "park": 1.02},
    2680: {"nom": "Petco Park", "equipe": "San Diego Padres", "lat": 32.707861, "lon": -117.157278, "azimuth": 0.0, "toit": "ouvert", "park": 0.94},
    2395: {"nom": "Oracle Park", "equipe": "San Francisco Giants", "lat": 37.778383, "lon": -122.389448, "azimuth": 85.0, "toit": "ouvert", "park": 0.94},
    680: {"nom": "T-Mobile Park", "equipe": "Seattle Mariners", "lat": 47.591333, "lon": -122.332510, "azimuth": 49.0, "toit": "retractable", "park": 0.85},
    2889: {"nom": "Busch Stadium", "equipe": "St. Louis Cardinals", "lat": 38.622567, "lon": -90.192867, "azimuth": 62.0, "toit": "ouvert", "park": 0.94},
    12: {"nom": "Tropicana Field", "equipe": "Tampa Bay Rays", "lat": 27.767778, "lon": -82.652500, "azimuth": 359.0, "toit": "fixe", "park": 0.94},
    5325: {"nom": "Globe Life Field", "equipe": "Texas Rangers", "lat": 32.747299, "lon": -97.081818, "azimuth": 30.0, "toit": "retractable", "park": 0.88},
    14: {"nom": "Rogers Centre", "equipe": "Toronto Blue Jays", "lat": 43.641550, "lon": -79.389150, "azimuth": 345.0, "toit": "retractable", "park": 1.02},
    3309: {"nom": "Nationals Park", "equipe": "Washington Nationals", "lat": 38.872861, "lon": -77.007501, "azimuth": 28.0, "toit": "ouvert", "park": 1.04},
}

# Codes FanGraphs vus, plus les variantes encore présentes dans d'anciens exports.
CODES_FG = {
    "Arizona Diamondbacks": ("ARI", "AZ"),
    "Atlanta Braves": ("ATL",),
    "Baltimore Orioles": ("BAL",),
    "Boston Red Sox": ("BOS",),
    "Chicago Cubs": ("CHC",),
    "Chicago White Sox": ("CHW", "CWS"),
    "Cincinnati Reds": ("CIN",),
    "Cleveland Guardians": ("CLE",),
    "Colorado Rockies": ("COL",),
    "Detroit Tigers": ("DET",),
    "Houston Astros": ("HOU",),
    "Kansas City Royals": ("KCR", "KC"),
    "Los Angeles Angels": ("LAA", "ANA"),
    "Los Angeles Dodgers": ("LAD",),
    "Miami Marlins": ("MIA", "FLA"),
    "Milwaukee Brewers": ("MIL",),
    "Minnesota Twins": ("MIN",),
    "New York Mets": ("NYM",),
    "New York Yankees": ("NYY",),
    "Athletics": ("ATH", "OAK"),
    "Philadelphia Phillies": ("PHI",),
    "Pittsburgh Pirates": ("PIT",),
    "San Diego Padres": ("SDP", "SD"),
    "San Francisco Giants": ("SFG", "SF"),
    "Seattle Mariners": ("SEA",),
    "St. Louis Cardinals": ("STL",),
    "Tampa Bay Rays": ("TBR", "TB"),
    "Texas Rangers": ("TEX",),
    "Toronto Blue Jays": ("TOR",),
    "Washington Nationals": ("WSN", "WSH", "WAS"),
}

_ALIAS = {
    "OAKLAND ATHLETICS": "Athletics",
    "ATHLETICS": "Athletics",
    "A S": "Athletics",
    "AS": "Athletics",
}

_PAR_EQUIPE = {}
for _vid, _stade in STADES.items():
    if _stade["nom"] != "Las Vegas Ballpark":
        _PAR_EQUIPE[_stade["equipe"]] = _vid


def _norm(nom) -> str:
    s = unicodedata.normalize("NFD", str(nom or ""))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(s.upper().replace(".", " ").replace("'", " ").split())


def nom_canonique(nom) -> str:
    """« Oakland Athletics » et « Athletics » désignent la même équipe."""
    brut = str(nom or "").strip()
    cle = _norm(brut)
    if cle in _ALIAS:
        return _ALIAS[cle]
    for equipe in CODES_FG:
        if _norm(equipe) == cle:
            return equipe
    return brut


def codes_fangraphs(nom) -> tuple[str, ...]:
    return CODES_FG.get(nom_canonique(nom), ())


def stade_du_match(equipe_domicile, venue_id=None, venue_nom=None) -> dict | None:
    """Stade réel du match. Un match des Athletics à Las Vegas n'est pas Sacramento."""
    if venue_id is not None:
        try:
            stade = STADES.get(int(venue_id))
        except (TypeError, ValueError):
            stade = None
        if stade:
            return {"venue_id": int(venue_id), **stade}
    nom_lieu = _norm(venue_nom)
    if nom_lieu:
        for vid, stade in STADES.items():
            if _norm(stade["nom"]) == nom_lieu:
                return {"venue_id": vid, **stade}
    vid = _PAR_EQUIPE.get(nom_canonique(equipe_domicile))
    if vid is None:
        return None
    return {"venue_id": vid, **STADES[vid]}


def toit_ferme(condition) -> bool | None:
    """True = fermé, False = ouvert, None = inconnu."""
    texte = str(condition or "").strip().lower()
    if not texte:
        return None
    if texte in ("roof closed", "dome", "closed"):
        return True
    if texte == "roof open":
        return False
    if "roof" in texte:
        return None
    return False


def facteur_meteo(temp_c, vent_ms, vent_deg, azimuth) -> float:
    """Même règle qu'avant : ±4 % selon la température, ±5 % selon le vent vers le centre."""
    facteur = 1.0
    if temp_c is not None:
        if temp_c > 27:
            facteur += 0.04
        elif temp_c < 15:
            facteur -= 0.04
    if vent_ms is not None and azimuth is not None and vent_ms * 2.237 > 8 and vent_deg is not None:
        vers = (float(vent_deg) + 180.0) % 360.0
        ecart = abs(vers - float(azimuth))
        if ecart > 180:
            ecart = 360 - ecart
        if ecart <= 45:
            facteur += 0.05
        elif ecart >= 135:
            facteur -= 0.05
    return round(facteur, 3)
