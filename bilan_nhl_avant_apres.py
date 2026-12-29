#!/usr/bin/env python3
"""
Bilan paper NHL avant / après la mise à jour modèle.

Tourne sur PythonAnywhere (tâche quotidienne) : le PC local peut être éteint.
Tant que le seuil de paris réglés post-maj n'est pas atteint, le script sort
sans Telegram. Au seuil, il écrit le rapport et envoie un seul message.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from io import StringIO

import requests

from config_env import load_project_env

load_project_env("nhl")

JOURNAL_NOM = "journal_trading_nhl_SEC2026xOmG.csv"
PA_DATA_DIR = "/home/chienblanc/data"
CUTOFF_DEFAULT = "2026-12-21 19:36"
SEUIL_DEFAULT = 50
CLV_ABS_MAX = 0.45
STATUTS_REGLES = {"GAGNÉ", "GAGNE", "PERDU"}


def _env_bool(key, default=False):
    return os.environ.get(key, str(default)).lower() in ("1", "true", "yes", "on")


def _f(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(str(val).replace(",", ".").replace("%", ""))
    except (TypeError, ValueError):
        return None


def _parse_dt(raw):
    s = (raw or "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _type_marche(pari):
    p = (pari or "").upper()
    if "OVER" in p or "UNDER" in p:
        return "OU"
    if "PUCK LINE" in p or "HANDICAP" in p or "-1.5" in p or "+1.5" in p:
        return "PL"
    return "ML"


def _candidats_journal():
    paths = []
    override = os.environ.get("NHL_JOURNAL_CSV")
    if override:
        paths.append(override)
    if os.path.isdir(PA_DATA_DIR):
        paths.append(os.path.join(PA_DATA_DIR, JOURNAL_NOM))
    here = os.path.dirname(os.path.abspath(__file__))
    paths.extend([
        os.path.join(here, JOURNAL_NOM),
        os.path.join(os.getcwd(), JOURNAL_NOM),
        os.path.join(os.path.expanduser("~"), JOURNAL_NOM),
    ])
    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def charger_journal():
    for path in _candidats_journal():
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            return path, rows
    url = os.environ.get(
        "NHL_JOURNAL_URL",
        "https://chienblanc.pythonanywhere.com/data/journal_trading_nhl_SEC2026xOmG.csv",
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(StringIO(text)))
    return url, rows


def _rapport_dir():
    if os.path.isdir(PA_DATA_DIR):
        return PA_DATA_DIR
    return os.path.dirname(os.path.abspath(__file__))


def _chemin_rapport():
    return os.path.join(_rapport_dir(), "bilan_nhl_avant_apres.txt")


def _chemin_flag():
    return os.path.join(_rapport_dir(), "bilan_nhl_avant_apres.done")


def _chemin_progress():
    return os.path.join(_rapport_dir(), "bilan_nhl_avant_apres_progress.txt")


def split_periodes(rows, cutoff):
    avant, apres = [], []
    for row in rows:
        dt = _parse_dt(row.get("Date"))
        if dt is None:
            continue
        statut = (row.get("Statut") or "").strip()
        if statut not in STATUTS_REGLES:
            continue
        item = dict(row)
        item["_dt"] = dt
        item["_marche"] = _type_marche(row.get("Pari"))
        item["_win"] = 1.0 if statut in ("GAGNÉ", "GAGNE") else 0.0
        (apres if dt >= cutoff else avant).append(item)
    return avant, apres


def _moyenne(vals):
    xs = [v for v in vals if v is not None]
    if not xs:
        return None
    return sum(xs) / len(xs)


def metriques(rows):
    n = len(rows)
    wins = sum(r["_win"] for r in rows)
    pnl = sum(_f(r.get("P&L")) or 0.0 for r in rows)
    mises = sum(_f(r.get("Mise_€")) or _f(r.get("Mise_EUR")) or 0.0 for r in rows)
    clv_all, clv_ok = [], []
    brier_m, brier_b = [], []
    p_models, outcomes = [], []
    mix = defaultdict(int)
    for r in rows:
        mix[r["_marche"]] += 1
        prise = _f(r.get("Cote_Prise"))
        close = _f(r.get("Cote_CLV"))
        if prise and close and prise > 1 and close > 1:
            clv = prise / close - 1.0
            clv_all.append(clv)
            if abs(clv) <= CLV_ABS_MAX:
                clv_ok.append(clv)
        cote_m = _f(r.get("Vraie_Cote_Bot"))
        if cote_m and cote_m > 1:
            p = 1.0 / cote_m
            p_models.append(p)
            outcomes.append(r["_win"])
            brier_m.append((p - r["_win"]) ** 2)
        if prise and prise > 1:
            pb = 1.0 / prise
            brier_b.append((pb - r["_win"]) ** 2)
    return {
        "n": n,
        "winrate": (wins / n) if n else None,
        "pnl": pnl,
        "roi": (pnl / mises) if mises else None,
        "clv": _moyenne(clv_ok),
        "clv_n": len(clv_ok),
        "clv_brut": _moyenne(clv_all),
        "brier_modele": _moyenne(brier_m),
        "brier_book": _moyenne(brier_b),
        "p_modele": _moyenne(p_models),
        "p_reel": _moyenne(outcomes),
        "mix": dict(mix),
    }


def lambdas_uniques(rows):
    seen = {}
    for r in rows:
        gid = (r.get("ID_Match") or "").split("|", 1)[0]
        if not gid or gid in seen:
            continue
        le, ld = _f(r.get("Lam_Ext")), _f(r.get("Lam_Dom"))
        se, sd = _f(r.get("Score_Ext")), _f(r.get("Score_Dom"))
        if None in (le, ld, se, sd):
            continue
        seen[gid] = (le + ld, se + sd)
    if not seen:
        return {"n": 0, "lam": None, "score": None, "corr_note": None}
    lams = [v[0] for v in seen.values()]
    scores = [v[1] for v in seen.values()]
    n = len(seen)
    mx, my = sum(lams) / n, sum(scores) / n
    num = sum((x - mx) * (y - my) for x, y in zip(lams, scores))
    denx = sum((x - mx) ** 2 for x in lams) ** 0.5
    deny = sum((y - my) ** 2 for y in scores) ** 0.5
    corr = (num / (denx * deny)) if denx and deny else None
    return {"n": n, "lam": mx, "score": my, "corr": corr}


def _fmt_pct(x, digits=1):
    if x is None:
        return "n/a"
    return f"{100.0 * x:+.{digits}f}%" if digits else f"{100.0 * x:.0f}%"


def _fmt_num(x, digits=3):
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def _bloc(titre, m):
    wr = "n/a" if m["winrate"] is None else f"{100.0 * m['winrate']:.1f}%"
    roi = "n/a" if m["roi"] is None else f"{100.0 * m['roi']:+.1f}%"
    clv = "n/a" if m["clv"] is None else f"{100.0 * m['clv']:+.2f}%"
    mix = m["mix"] or {}
    mix_s = f"ML {mix.get('ML', 0)} / PL {mix.get('PL', 0)} / OU {mix.get('OU', 0)}"
    pmod = "n/a" if m["p_modele"] is None else f"{100.0 * m['p_modele']:.1f}%"
    preel = "n/a" if m["p_reel"] is None else f"{100.0 * m['p_reel']:.1f}%"
    return "\n".join([
        f"{titre} — n={m['n']} | {mix_s}",
        f"  Winrate {wr} | ROI {roi} | P&L {m['pnl']:+.1f} €",
        f"  CLV moy {clv} (n={m['clv_n']}, |CLV|≤45%)",
        f"  Brier modèle {_fmt_num(m['brier_modele'], 4)} vs book {_fmt_num(m['brier_book'], 4)}",
        f"  p modèle {pmod} vs réalisé {preel}",
    ])


def _delta(apres, avant, key, pct=False):
    a, b = apres.get(key), avant.get(key)
    if a is None or b is None:
        return "n/a"
    d = a - b
    if pct:
        return f"{100.0 * d:+.2f} pts"
    return f"{d:+.4f}"


def construire_rapport(avant, apres, cutoff, seuil):
    m_av, m_ap = metriques(avant), metriques(apres)
    ml_av = metriques([r for r in avant if r["_marche"] == "ML"])
    ml_ap = metriques([r for r in apres if r["_marche"] == "ML"])
    pl_av = metriques([r for r in avant if r["_marche"] == "PL"])
    pl_ap = metriques([r for r in apres if r["_marche"] == "PL"])
    ou_av = metriques([r for r in avant if r["_marche"] == "OU"])
    ou_ap = metriques([r for r in apres if r["_marche"] == "OU"])
    lam_av, lam_ap = lambdas_uniques(avant), lambdas_uniques(apres)
    lignes = [
        "NHL paper — comparatif avant / après mise à jour",
        f"Coupure : {cutoff.strftime('%Y-%m-%d %H:%M')} | seuil {seuil} réglés post-maj",
        f"Généré : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        "",
        "Lecture : le mix change (OU shadow après maj). Comparer surtout ML et PL,",
        "puis CLV / Brier / calibration. Le ROI global reste secondaire.",
        "",
        _bloc("AVANT (tous marchés)", m_av),
        _bloc("APRÈS (tous marchés)", m_ap),
        "",
        "Deltas APRÈS − AVANT (tous marchés)",
        f"  CLV {_delta(m_ap, m_av, 'clv', pct=True)} | Brier modèle {_delta(m_ap, m_av, 'brier_modele')}",
        f"  p modèle {_delta(m_ap, m_av, 'p_modele', pct=True)} | p réalisé {_delta(m_ap, m_av, 'p_reel', pct=True)}",
        "",
        _bloc("AVANT ML", ml_av),
        _bloc("APRÈS ML", ml_ap),
        f"  Δ CLV ML {_delta(ml_ap, ml_av, 'clv', pct=True)} | Δ Brier ML {_delta(ml_ap, ml_av, 'brier_modele')}",
        "",
        _bloc("AVANT PL", pl_av),
        _bloc("APRÈS PL", pl_ap),
        f"  Δ CLV PL {_delta(pl_ap, pl_av, 'clv', pct=True)} | Δ Brier PL {_delta(pl_ap, pl_av, 'brier_modele')}",
        "",
        _bloc("AVANT OU", ou_av),
        _bloc("APRÈS OU (shadow → attendu ~0 pari paper)", ou_ap),
        "",
        "Totaux λ vs score (matchs uniques)",
        f"  AVANT n={lam_av['n']} | λ moy {_fmt_num(lam_av['lam'], 2)} | score moy {_fmt_num(lam_av['score'], 2)} | corr {_fmt_num(lam_av.get('corr'), 3)}",
        f"  APRÈS n={lam_ap['n']} | λ moy {_fmt_num(lam_ap['lam'], 2)} | score moy {_fmt_num(lam_ap['score'], 2)} | corr {_fmt_num(lam_ap.get('corr'), 3)}",
        "",
        "Brier plus bas = mieux. CLV plus haut = mieux. |p modèle − p réalisé| plus petit = mieux.",
    ]
    return "\n".join(lignes)


def telegram_envoyer(texte):
    token = os.environ.get("TELEGRAM_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        print("Telegram absent — rapport fichier uniquement")
        return False
    # Telegram limite ~4096 caractères
    payload = texte if len(texte) <= 3900 else texte[:3890] + "\n…"
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": payload},
            timeout=15,
        )
        if r.status_code != 200:
            print(f"Telegram HTTP {r.status_code}")
            return False
        return True
    except Exception as e:
        print(f"Telegram erreur : {e}")
        return False


def main():
    if not _env_bool("NHL_BILAN_AUTO", True):
        print("NHL_BILAN_AUTO=false — rien à faire")
        return 0
    seuil = int(float(os.environ.get("NHL_BILAN_SEUIL", str(SEUIL_DEFAULT))))
    cutoff = _parse_dt(os.environ.get("NHL_BILAN_CUTOFF", CUTOFF_DEFAULT))
    if cutoff is None:
        print("NHL_BILAN_CUTOFF invalide")
        return 1
    source, rows = charger_journal()
    avant, apres = split_periodes(rows, cutoff)
    n_ap = len(apres)
    progress = (
        f"NHL bilan auto — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC\n"
        f"Journal : {source}\n"
        f"Avant : {len(avant)} réglés | Après : {n_ap}/{seuil} réglés\n"
    )
    with open(_chemin_progress(), "w", encoding="utf-8") as f:
        f.write(progress)
    print(progress.strip())
    if n_ap < seuil:
        print(f"Pas encore assez de data ({n_ap}/{seuil}).")
        return 0
    if os.path.isfile(_chemin_flag()):
        print("Bilan déjà envoyé — flag présent.")
        return 0
    rapport = construire_rapport(avant, apres, cutoff, seuil)
    with open(_chemin_rapport(), "w", encoding="utf-8") as f:
        f.write(rapport + "\n")
    print(rapport)
    ok = telegram_envoyer("🏒 " + rapport)
    with open(_chemin_flag(), "w", encoding="utf-8") as f:
        f.write(datetime.now(timezone.utc).isoformat() + "\n")
        f.write("telegram_ok=" + ("1" if ok else "0") + "\n")
    print("Bilan écrit" + (" et Telegram envoyé." if ok else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
