#!/usr/bin/env python3
"""Agent MLB paper : lit les journaux, note, propose. Ne modifie aucun paramètre.

Usage :
  python mlb_agent.py
  python mlb_agent.py --out rapport_agent_mlb.txt
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from config_env import load_project_env

load_project_env("mlb")

ROOT = Path(__file__).resolve().parent
PA_DATA = Path("/home/chienblanc/data")
TAG = os.environ.get("MLB_SAISON_TAG", "SEC2027").strip() or "SEC2027"
SEMAINES_MIN = float(os.environ.get("MLB_AGENT_SEMAINES_MIN", "3"))
N_CLEV_MIN = int(os.environ.get("MLB_AGENT_N_CLEV", "80"))
N_EVAL_MIN = int(os.environ.get("MLB_AGENT_N_EVAL", "150"))
SAISON_DEBUT = os.environ.get("MLB_SAISON_DEBUT", "").strip()


def _candidats(nom: str) -> list[Path]:
    out = []
    if PA_DATA.is_dir():
        out.append(PA_DATA / nom)
    out.extend([ROOT / nom, Path.cwd() / nom])
    vus, uniq = set(), []
    for p in out:
        if p not in vus:
            vus.add(p)
            uniq.append(p)
    return uniq


def _url_pa(nom: str) -> str:
    if nom.startswith("sniper_history_f5_"):
        return os.environ.get(
            "MLB_URL_F5",
            f"https://chienblanc.pythonanywhere.com/data/{nom}",
        )
    if nom.startswith("sniper_history_"):
        return os.environ.get(
            "MLB_URL_FG",
            f"https://chienblanc.pythonanywhere.com/data/{nom}",
        )
    if nom.startswith("journal_evaluations_mlb_"):
        return os.environ.get(
            "MLB_URL_EVAL",
            f"https://chienblanc.pythonanywhere.com/data/{nom}",
        )
    return f"https://chienblanc.pythonanywhere.com/data/{nom}"


def charger_csv(nom: str) -> tuple[pd.DataFrame, str]:
    """Lit le journal local et celui de PythonAnywhere, puis garde le plus complet."""
    meilleur, source, score = pd.DataFrame(), "absent", -1
    for path in _candidats(nom):
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if len(df) > score:
            meilleur, source, score = df, str(path), len(df)
    url = _url_pa(nom)
    try:
        rep = requests.get(url, timeout=30)
        if rep.status_code == 200 and rep.text.strip():
            df = pd.read_csv(StringIO(rep.text))
            if len(df) > score:
                meilleur, source, score = df, f"PA · {url} ({len(df)} lignes)", len(df)
    except Exception:
        pass
    return meilleur, source


def _statut(val) -> str:
    s = str(val)
    try:
        s = s.encode("latin-1").decode("utf-8")
    except Exception:
        pass
    u = s.upper()
    if "GAGN" in u:
        return "GAGNE"
    if "PERDU" in u:
        return "PERDU"
    if "REMBOURS" in u or "PUSH" in u or "VOID" in u:
        return "VOID"
    return "AUTRE"


def _ic(serie: pd.Series) -> dict:
    s = pd.to_numeric(serie, errors="coerce").dropna()
    n = int(len(s))
    if n == 0:
        return {"n": 0, "moy": None, "bas": None, "haut": None}
    moy = float(s.mean())
    if n < 2:
        return {"n": n, "moy": moy, "bas": None, "haut": None}
    se = float(s.std(ddof=1)) / (n ** 0.5)
    return {"n": n, "moy": moy, "bas": moy - 1.96 * se, "haut": moy + 1.96 * se}


def _fmt_ic(st: dict, unite: str = "%") -> str:
    if not st or st.get("moy") is None:
        return "n/a"
    if st.get("bas") is None:
        return f"{st['moy']:+.2f} {unite} (n={st['n']})"
    return f"{st['moy']:+.2f} {unite} [{st['bas']:+.2f} ; {st['haut']:+.2f}] n={st['n']}"


def _marche(pari: str, segment: str) -> str:
    u = str(pari).upper()
    typ = "OU" if ("OVER" in u or "UNDER" in u) else "ML"
    return f"{segment} {typ}"


def preparer_tickets(df: pd.DataFrame, segment: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["Segment"] = segment
    out["Statut"] = out["Result"].map(_statut) if "Result" in out.columns else "AUTRE"
    out["Marche"] = out["Pari"].map(lambda p: _marche(p, segment)) if "Pari" in out.columns else segment
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce") if "Date" in out.columns else pd.NaT
    out["Cote"] = pd.to_numeric(out.get("Cote"), errors="coerce")
    return out


def roi_1u(term: pd.DataFrame) -> dict:
    if term.empty:
        return {"n": 0, "moy": None, "bas": None, "haut": None}
    ret = pd.Series(-1.0, index=term.index)
    ret = ret.mask(term["Statut"].eq("GAGNE"), term["Cote"] - 1.0)
    st = _ic(ret * 100.0)
    return st


def closes(term: pd.DataFrame) -> pd.DataFrame:
    if term.empty:
        return term
    if "CLV_OK" in term.columns:
        ok = term["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
        return term.loc[ok].copy()
    clv = pd.to_numeric(term.get("CLV_Fermeture"), errors="coerce")
    return term.loc[clv.notna() & (clv != 0)].copy()


def brier_tickets(term: pd.DataFrame) -> dict:
    if term.empty or "Cote" not in term.columns:
        return {"n": 0, "brier": None, "gap": None, "gap_ic": None}
    cote = pd.to_numeric(term["Cote"], errors="coerce")
    if "Edge" in term.columns:
        edge = term["Edge"].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
        edge = pd.to_numeric(edge, errors="coerce")
    else:
        edge = pd.Series(pd.NA, index=term.index)
    p = edge / 100.0 + 1.0 / cote
    if "P_Modele" in term.columns:
        pj = pd.to_numeric(term["P_Modele"], errors="coerce")
        proche = pj.notna() & ((pj - p).abs() <= 0.02)
        p = p.where(~proche, pj)
    y = (term["Statut"] == "GAGNE").astype(float)
    ok = p.between(0.05, 0.95) & cote.notna()
    if not ok.any():
        return {"n": 0, "brier": None, "gap": None, "gap_ic": None}
    gap = (y[ok] - p[ok]) * 100.0
    return {
        "n": int(ok.sum()),
        "brier": float(((p[ok] - y[ok]) ** 2).mean()),
        "gap": float(gap.mean()),
        "gap_ic": _ic(gap),
    }


def debut_saison(tickets: pd.DataFrame) -> datetime | None:
    if SAISON_DEBUT:
        try:
            return datetime.strptime(SAISON_DEBUT[:10], "%Y-%m-%d")
        except ValueError:
            pass
    if tickets.empty or "Date" not in tickets.columns:
        return None
    d = tickets["Date"].dropna()
    if d.empty:
        return None
    return pd.Timestamp(d.min()).to_pydatetime().replace(tzinfo=None)


def semaines_ecoulees(debut: datetime | None, maintenant: datetime) -> float | None:
    if debut is None:
        return None
    return max(0.0, (maintenant - debut).total_seconds() / (7 * 86400))


def lecture_timing(eval_df: pd.DataFrame) -> str:
    if eval_df is None or eval_df.empty or "CLV_OK" not in eval_df.columns:
        return "Timing : journal d’évaluation sans clôture validée."
    ok = eval_df["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
    sub = eval_df.loc[ok]
    c180 = pd.to_numeric(sub.get("CLEV_T180"), errors="coerce").dropna() if "CLEV_T180" in sub.columns else pd.Series(dtype=float)
    c30 = pd.to_numeric(sub.get("CLEV_T30"), errors="coerce").dropna() if "CLEV_T30" in sub.columns else pd.Series(dtype=float)
    if len(c180) < 20 or len(c30) < 20:
        return (
            f"Timing : pas encore assez de points appariés "
            f"(180 min n={len(c180)}, 30 min n={len(c30)})."
        )
    m180, m30 = float(c180.mean()), float(c30.mean())
    if m30 > m180 + 0.5 and m180 < 0:
        return (
            f"Timing : CLEV 180 min {m180:+.2f} % → 30 min {m30:+.2f} %. "
            "Le prix s’améliore en se rapprochant du match."
        )
    if m30 < 0 and m180 < 0:
        return (
            f"Timing : CLEV encore négative à 30 min ({m30:+.2f} %). "
            "Le sujet est plutôt le paramètre ou le modèle."
        )
    return f"Timing : CLEV 180 min {m180:+.2f} % · 30 min {m30:+.2f} %."


def analyser(maintenant: datetime | None = None) -> dict:
    maintenant = maintenant or datetime.now()
    fg, src_fg = charger_csv(f"sniper_history_{TAG}.csv")
    f5, src_f5 = charger_csv(f"sniper_history_f5_{TAG}.csv")
    ev, src_ev = charger_csv(f"journal_evaluations_mlb_{TAG}.csv")
    tickets = pd.concat(
        [preparer_tickets(fg, "FG"), preparer_tickets(f5, "F5")],
        ignore_index=True,
    ) if (not fg.empty or not f5.empty) else pd.DataFrame()
    term = tickets[tickets["Statut"].isin(["GAGNE", "PERDU"])].copy() if not tickets.empty else pd.DataFrame()
    debut = debut_saison(tickets)
    semaines = semaines_ecoulees(debut, maintenant)
    pret_temps = semaines is not None and semaines >= SEMAINES_MIN

    marches = []
    propositions = []
    if not term.empty:
        for marche, part in term.groupby("Marche"):
            rel = closes(part)
            clev = _ic(rel["CLV_Novig"]) if "CLV_Novig" in rel.columns else {"n": 0, "moy": None, "bas": None, "haut": None}
            clv = _ic(rel["CLV_Fermeture"]) if "CLV_Fermeture" in rel.columns else {"n": 0, "moy": None, "bas": None, "haut": None}
            roi = roi_1u(part)
            br = brier_tickets(part)
            ligne = {
                "marche": marche,
                "n": int(len(part)),
                "roi": roi,
                "clv": clv,
                "clev": clev,
                "brier": br,
            }
            marches.append(ligne)
            if (
                pret_temps
                and clev["n"] >= N_CLEV_MIN
                and clev.get("haut") is not None
                and clev["haut"] < 0
            ):
                controle = "CLV brute aussi sous 0" if clv.get("haut") is not None and clv["haut"] < 0 else "CLV brute ne confirme pas encore"
                propositions.append({
                    "marche": marche,
                    "type": "prix",
                    "motif": f"CLEV {_fmt_ic(clev)} entièrement sous 0. {controle}.",
                    "regle": "Ne pas changer le script tout seul. Geler une règle candidate et la tester sur les matchs suivants.",
                })

    eval_n = 0
    eval_brier = None
    eval_gap_ic = None
    if not ev.empty and {"Resultat", "P_Modele_Derniere"}.issubset(ev.columns):
        reg = ev[ev["Resultat"].astype(str).str.upper().isin(["GAGNE", "PERDU"])].copy()
        p = pd.to_numeric(reg["P_Modele_Derniere"], errors="coerce")
        y = (reg["Resultat"].astype(str).str.upper() == "GAGNE").astype(float)
        ok = p.between(0.05, 0.95)
        eval_n = int(ok.sum())
        if eval_n:
            eval_brier = float(((p[ok] - y[ok]) ** 2).mean())
            eval_gap_ic = _ic((y[ok] - p[ok]) * 100.0)
            if (
                pret_temps
                and eval_n >= N_EVAL_MIN
                and eval_gap_ic.get("haut") is not None
                and eval_gap_ic["haut"] < 0
            ):
                propositions.append({
                    "marche": "toutes lignes évaluées",
                    "type": "modele",
                    "motif": f"Gap calibration {_fmt_ic(eval_gap_ic, 'pp')} entièrement sous 0 sur {eval_n} lignes.",
                    "regle": "Proposition de recalibrage seulement. Validation sur les lignes suivantes, pas sur celles qui ont servi au diagnostic.",
                })

    if tickets.empty and ev.empty:
        statut = "ATTENTE_DONNEES"
    elif not pret_temps or (not propositions):
        statut = "OBSERVATION"
    else:
        statut = "PROPOSITION"

    return {
        "tag": TAG,
        "maintenant": maintenant,
        "sources": {"fg": src_fg, "f5": src_f5, "eval": src_ev},
        "debut": debut,
        "semaines": semaines,
        "statut": statut,
        "marches": marches,
        "eval_n": eval_n,
        "eval_brier": eval_brier,
        "eval_gap_ic": eval_gap_ic,
        "timing": lecture_timing(ev),
        "propositions": propositions,
        "n_tickets": int(len(term)),
    }


def rendre(bilan: dict) -> str:
    lignes = [
        "AGENT MLB PAPER",
        f"Généré : {bilan['maintenant']:%Y-%m-%d %H:%M}",
        f"Saison : {bilan['tag']}",
        f"Statut : {bilan['statut']}",
        "L’agent ne modifie aucun paramètre.",
        "",
        f"Sources : FG {bilan['sources']['fg']} | F5 {bilan['sources']['f5']} | éval {bilan['sources']['eval']}",
        f"Tickets réglés : {bilan['n_tickets']}",
    ]
    if bilan["debut"] is None:
        lignes.append("Début de suivi : pas encore de ticket daté.")
    else:
        sem = bilan["semaines"]
        lignes.append(
            f"Début de suivi : {bilan['debut']:%Y-%m-%d} · "
            f"{sem:.1f} semaine(s) · seuil proposition {SEMAINES_MIN:g} semaines"
        )
    lignes.append("")
    lignes.append("PAR MARCHÉ")
    if not bilan["marches"]:
        lignes.append("Aucun ticket réglé.")
    for m in bilan["marches"]:
        br = m["brier"]
        brier_txt = "n/a" if br["brier"] is None else f"{br['brier']:.4f}"
        lignes.append(
            f"- {m['marche']} | N={m['n']} | ROI 1U {_fmt_ic(m['roi'])} | "
            f"CLV {_fmt_ic(m['clv'])} | CLEV {_fmt_ic(m['clev'])} | Brier {brier_txt}"
        )
    lignes.append("")
    lignes.append("LIGNES ÉVALUÉES")
    if bilan["eval_brier"] is None:
        lignes.append("Pas encore de lignes réglées.")
    else:
        lignes.append(
            f"N={bilan['eval_n']} | Brier {bilan['eval_brier']:.4f} | "
            f"gap {_fmt_ic(bilan['eval_gap_ic'], 'pp')}"
        )
    lignes.append(bilan["timing"])
    lignes.append("")
    lignes.append("PROPOSITIONS")
    if not bilan["propositions"]:
        lignes.append(
            "Aucune. Il faut "
            f"{SEMAINES_MIN:g} semaines, {N_CLEV_MIN} clôtures CLEV par marché "
            f"ou {N_EVAL_MIN} lignes évaluées, et un IC entièrement du mauvais côté."
        )
    for p in bilan["propositions"]:
        lignes.append(f"- [{p['type']}] {p['marche']} : {p['motif']}")
        lignes.append(f"  {p['regle']}")
    lignes.append("")
    lignes.append(
        "Validation d’une règle candidate : matchs suivants uniquement, "
        "150 clôtures appariées ou 300 lignes évaluées, IC de l’écart entièrement favorable."
    )
    return "\n".join(lignes) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent MLB paper, lecture seule")
    parser.add_argument("--out", default=str(ROOT / "rapport_agent_mlb.txt"))
    args = parser.parse_args()
    bilan = analyser()
    texte = rendre(bilan)
    Path(args.out).write_text(texte, encoding="utf-8")
    print(texte)
    print(f"Rapport écrit : {args.out}")


if __name__ == "__main__":
    main()
