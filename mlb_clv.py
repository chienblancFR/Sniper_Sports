"""
Mesure MLB : matching Pinnacle, clôture / CLV (brute et no-vig) et journal enrichi.

Module sans dépendance à statsapi, pour être testable hors ligne (test_clv_mlb.py).
Utilisé par sniper_mlb_v11_god_mode.py. Ne décide d'aucun pari.
"""
from __future__ import annotations

import os
import unicodedata
from datetime import datetime, timedelta, timezone

import pandas as pd
from scipy.stats import nbinom

from odds_devig import proba_no_vig_shin_2way

SUFFIXE_F5 = "_1st_5_innings"

# Variance / moyenne des runs, mesurée sur 2351 matchs 2026 : 2.1 à 2.3 (Poisson = 1).
DISPERSION_RUNS = 2.15

COLONNES_CLOTURE = [
    "Cote_Fermeture", "CLV_Fermeture", "Cote_Fermeture_Brute", "Ligne_Fermeture",
    "P_Close_Novig", "CLV_Novig", "Close_Min_Avant", "CLV_OK",
]
# Colonnes texte parfois vides : pandas les lirait en float et refuserait une chaîne.
COLONNES_TEXTE = ["Result", "CLV_OK", "Kickoff", "Mode"]


# ──────────────────────────────────────────────────────────────
# Équipes et événements
# ──────────────────────────────────────────────────────────────
def norm_equipe(nom) -> str:
    s = unicodedata.normalize("NFD", str(nom or ""))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(s.upper().replace(".", "").split())


def meme_equipe(a, b) -> bool:
    """« St. Louis » = « St Louis », « Athletics » = « Oakland Athletics »."""
    na, nb = norm_equipe(a), norm_equipe(b)
    return bool(na and nb) and (na == nb or na in nb or nb in na)


def parse_iso(val) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def extraire_marches(bookmakers, suffixe: str = "") -> dict:
    """{'h2h': {equipe: cote}, 'total': {'line', 'over', 'under'} | None} — Pinnacle seulement."""
    out = {"h2h": {}, "total": None}
    for bm in bookmakers or []:
        if bm.get("key", "pinnacle") != "pinnacle":
            continue
        for m in bm.get("markets", []):
            outcomes = m.get("outcomes", [])
            if m.get("key") == f"h2h{suffixe}" and len(outcomes) == 2:
                out["h2h"] = {o["name"]: float(o["price"]) for o in outcomes}
            elif m.get("key") == f"totals{suffixe}":
                par_nom = {o.get("name"): o for o in outcomes}
                o, u = par_nom.get("Over"), par_nom.get("Under")
                if o and u and o.get("point") is not None and o["point"] == u.get("point"):
                    out["total"] = {
                        "line": float(o["point"]), "over": float(o["price"]), "under": float(u["price"]),
                    }
    return out


def parser_evenements(data) -> list[dict]:
    events = []
    for g in data or []:
        commence = parse_iso(g.get("commence_time"))
        if commence is None:
            continue
        events.append({
            "id": g.get("id"), "home": g.get("home_team"), "away": g.get("away_team"),
            "commence": commence, **extraire_marches(g.get("bookmakers")),
        })
    return events


def trouver_evenement(events, home, away, kickoff, tolerance_h: float = 2.0) -> dict | None:
    """
    Événement des deux équipes dont l'heure est la plus proche du match.
    L'heure évite de prendre la cote du lendemain (même série) ou du 2e match d'un doubleheader.
    """
    ko = kickoff if isinstance(kickoff, datetime) else parse_iso(kickoff)
    if ko is None:
        return None
    cands = [e for e in events if meme_equipe(e["home"], home) and meme_equipe(e["away"], away)]
    if not cands:
        return None
    best = min(cands, key=lambda e: abs(e["commence"] - ko))
    return best if abs(best["commence"] - ko) <= timedelta(hours=tolerance_h) else None


# ──────────────────────────────────────────────────────────────
# Totaux : ramener une clôture à la ligne prise
# ──────────────────────────────────────────────────────────────
def p_over_sans_push(mu: float, line: float, dispersion: float = DISPERSION_RUNS) -> float:
    """P(over | pas de push), binomiale négative de variance = dispersion × moyenne."""
    n, p = mu / (dispersion - 1.0), 1.0 / dispersion
    over = float(nbinom.sf(int(line), n, p))
    under = float(nbinom.cdf(int(line) - 1 if float(line).is_integer() else int(line), n, p))
    return over / (over + under)


def mu_implicite(p_over: float, line: float, dispersion: float = DISPERSION_RUNS) -> float:
    """Total moyen pour lequel la ligne donne cette probabilité d'over."""
    lo, hi = 0.05, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if p_over_sans_push(mid, line, dispersion) < p_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def calculer_cloture(pari, cote_prise, marches, home, away, dispersion: float = DISPERSION_RUNS) -> dict | None:
    """
    Clôture d'un ticket. Si la ligne du total a bougé, la probabilité de clôture est
    ramenée à la ligne prise ; comparer les deux cotes telles quelles serait faux.
    None si le marché n'est pas coté.
    """
    sel = str(pari).upper().strip()
    if sel.startswith("F5 "):
        sel = sel[3:].strip()
    cote_prise = float(cote_prise)
    ligne_close = None

    if sel.startswith(("OVER", "UNDER")):
        t = (marches or {}).get("total")
        if not t:
            return None
        est_over = sel.startswith("OVER")
        line = float(sel.split()[-1])
        p_over, p_under = proba_no_vig_shin_2way(t["over"], t["under"])
        if p_over is None:
            return None
        ligne_close = t["line"]
        brute = t["over"] if est_over else t["under"]
        if ligne_close == line:
            p_close, equivalente = (p_over if est_over else p_under), brute
        else:
            po = p_over_sans_push(mu_implicite(p_over, ligne_close, dispersion), line, dispersion)
            p_close = po if est_over else 1.0 - po
            equivalente = 1.0 / (p_close * (1.0 / t["over"] + 1.0 / t["under"]))
    else:
        h2h = (marches or {}).get("h2h") or {}
        if len(h2h) != 2:
            return None
        cote_h = next((c for n, c in h2h.items() if meme_equipe(n, home)), None)
        cote_a = next((c for n, c in h2h.items() if meme_equipe(n, away)), None)
        if cote_h is None or cote_a is None:
            return None
        if meme_equipe(sel, home):
            brute, opposee = cote_h, cote_a
        elif meme_equipe(sel, away):
            brute, opposee = cote_a, cote_h
        else:
            return None
        p_close, _ = proba_no_vig_shin_2way(brute, opposee)
        if p_close is None:
            return None
        equivalente = brute

    return {
        "Cote_Fermeture": round(equivalente, 3),
        "CLV_Fermeture": round((cote_prise / equivalente - 1.0) * 100, 2),
        "Cote_Fermeture_Brute": brute,
        "Ligne_Fermeture": ligne_close,
        "P_Close_Novig": round(p_close, 4),
        "CLV_Novig": round((cote_prise * p_close - 1.0) * 100, 2),
    }


# ──────────────────────────────────────────────────────────────
# Journal
# ──────────────────────────────────────────────────────────────
def lire_journal(path: str) -> pd.DataFrame:
    """Lève une exception si le fichier est illisible : ne jamais écraser un journal abîmé."""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    for col in COLONNES_TEXTE:
        if col in df.columns:
            df[col] = df[col].astype(object)
    return df


def ecrire_journal(path: str, df: pd.DataFrame) -> None:
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


def ajouter_ligne(path: str, data: dict) -> None:
    """Ajout aligné sur les noms de colonnes, même si le fichier a un ancien en-tête."""
    df = lire_journal(path)
    ligne = pd.DataFrame([data])
    if not df.empty:
        cols = list(df.columns) + [c for c in ligne.columns if c not in df.columns]
        ligne = pd.concat([df.astype(object), ligne.astype(object)], ignore_index=True)[cols]
    ecrire_journal(path, ligne)


def tickets_proches(path: str, now: datetime, fenetre_min: float) -> int:
    """Nombre de tickets en attente dont le match commence dans la fenêtre."""
    df = lire_journal(path)
    if df.empty or "Kickoff" not in df.columns:
        return 0
    n = 0
    for val in df.loc[df["Result"] == "En attente", "Kickoff"]:
        ko = parse_iso(val)
        if ko and now < ko <= now + timedelta(minutes=fenetre_min):
            n += 1
    return n


def actualiser_journal(path: str, events: list[dict], lire_f5, now: datetime, *,
                       ok_max_min: float = 30.0, fenetre_min: float | None = None,
                       dispersion: float = DISPERSION_RUNS) -> dict:
    """
    Met à jour la clôture des tickets en attente dont le match n'a pas commencé.
    lire_f5(event_id) -> marchés F5 ou None. `CLV_OK=OUI` seulement si le relevé
    date de moins de `ok_max_min` minutes avant le match.
    """
    stats = {"en_attente": 0, "maj": 0, "commence": 0, "sans_match": 0, "sans_marche": 0}
    df = lire_journal(path)
    if df.empty or "Kickoff" not in df.columns:
        return stats
    for col in COLONNES_CLOTURE:
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype(object)

    for idx in df.index[df["Result"] == "En attente"]:
        ko = parse_iso(df.at[idx, "Kickoff"])
        if fenetre_min is not None and not (ko and now < ko <= now + timedelta(minutes=fenetre_min)):
            continue
        stats["en_attente"] += 1
        away, _, home = str(df.at[idx, "Match"]).partition(" @ ")
        evt = trouver_evenement(events, home, away, ko)
        if evt is None:
            stats["commence" if ko and ko <= now else "sans_match"] += 1
            continue
        if evt["commence"] <= now:  # cotes live : jamais une clôture
            stats["commence"] += 1
            continue
        pari = str(df.at[idx, "Pari"])
        marches = lire_f5(evt["id"]) if pari.upper().startswith("F5 ") else evt
        clot = calculer_cloture(pari, df.at[idx, "Cote"], marches, home, away, dispersion)
        if clot is None:
            stats["sans_marche"] += 1
            continue
        minutes = (evt["commence"] - now).total_seconds() / 60.0
        clot["Close_Min_Avant"] = round(minutes, 1)
        clot["CLV_OK"] = "OUI" if minutes <= ok_max_min else "NON"
        for col, val in clot.items():
            df.at[idx, col] = val
        stats["maj"] += 1

    if stats["maj"]:
        ecrire_journal(path, df)
    return stats
