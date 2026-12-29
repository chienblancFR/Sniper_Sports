"""Journal de toutes les lignes MLB évaluées, tickets pris compris.

Une ligne = un match + une sélection. Les scans suivants mettent à jour
la dernière cote vue avant le match, sans créer de doublon.
Sert à calibrer le modèle en fin de saison, y compris sur les edges négatifs.
Ne décide d'aucun pari.
"""
from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path

PA_DATA_DIR = "/home/chienblanc/data"
# Points fixes avant le match, en minutes. Une case reste vide si aucun scan n'est tombé dans la fenêtre.
CHECKPOINTS_MIN = (180, 120, 60, 30)
CLV_OK_MAX_MIN = 30.0

COLONNES = [
    "Date_Premiere",
    "Date_Derniere",
    "GameID",
    "Kickoff",
    "Match",
    "Exterieur",
    "Domicile",
    "Marche",
    "Pari",
    "Ligne",
    "Cote_Premiere",
    "Cote_Derniere",
    "P_Brute_Premiere",
    "P_Brute_Derniere",
    "P_Modele_Premiere",
    "P_Modele_Derniere",
    "Edge_Premier",
    "Edge_Dernier",
    "Min_Avant_Premiere",
    "Min_Avant_Derniere",
    "Pris",
    "Cote_Fermeture",
    "P_Close_Novig",
    "CLV",
    "CLEV",
    "CLV_OK",
    "Resultat",
    "Score_Ext",
    "Score_Dom",
]
for _cp in CHECKPOINTS_MIN:
    COLONNES.extend([
        f"Cote_T{_cp}",
        f"Edge_T{_cp}",
        f"P_Modele_T{_cp}",
        f"Min_T{_cp}",
        f"CLV_T{_cp}",
        f"CLEV_T{_cp}",
    ])


def chemin_evaluations(nom_csv: str) -> str:
    if os.path.isdir(PA_DATA_DIR):
        return os.path.join(PA_DATA_DIR, nom_csv)
    return nom_csv


def _maintenant() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _fnum(val):
    try:
        if val is None or val == "":
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _lire(path: str) -> list[dict]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _ecrire(path: str, rows: list[dict]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in COLONNES})
    os.replace(tmp, path)


def _cle(row: dict) -> tuple[str, str]:
    return (str(row.get("GameID") or ""), str(row.get("Pari") or ""))


def _parse_kickoff(kickoff: str):
    if not kickoff:
        return None
    try:
        raw = str(kickoff).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _kickoff_passe(kickoff: str) -> bool:
    dt = _parse_kickoff(kickoff)
    if dt is None:
        return False
    return datetime.now(timezone.utc) >= dt


def _minutes_avant(kickoff: str):
    dt = _parse_kickoff(kickoff)
    if dt is None:
        return None
    return (dt - datetime.now(timezone.utc)).total_seconds() / 60.0


def _clv(cote_ref, cote_close):
    a, b = _fnum(cote_ref), _fnum(cote_close)
    if a is None or b is None or a <= 1.0 or b <= 1.0:
        return ""
    return f"{((a / b) - 1.0) * 100:.2f}"


def _clev(cote_ref, p_close):
    a, p = _fnum(cote_ref), _fnum(p_close)
    if a is None or p is None or a <= 1.0 or not (0.0 < p < 1.0):
        return ""
    return f"{(a * p - 1.0) * 100:.2f}"


def _fenetre_checkpoint(minutes: float, checkpoint: int) -> bool:
    plus_serre = max((c for c in CHECKPOINTS_MIN if c < checkpoint), default=0)
    return plus_serre < minutes <= checkpoint


def _poser_checkpoints(row: dict, minutes, cote_s: str, edge_s: str, p_modele_s: str) -> None:
    if minutes is None or minutes <= 0:
        return
    for cp in CHECKPOINTS_MIN:
        if _fenetre_checkpoint(minutes, cp) and not str(row.get(f"Cote_T{cp}") or "").strip():
            row[f"Cote_T{cp}"] = cote_s
            row[f"Edge_T{cp}"] = edge_s
            row[f"P_Modele_T{cp}"] = p_modele_s
            row[f"Min_T{cp}"] = f"{minutes:.1f}"


def _clev_checkpoints(row: dict) -> None:
    cote_close = row.get("Cote_Fermeture")
    p_close = row.get("P_Close_Novig")
    for cp in CHECKPOINTS_MIN:
        cote_cp = row.get(f"Cote_T{cp}")
        row[f"CLV_T{cp}"] = _clv(cote_cp, cote_close)
        row[f"CLEV_T{cp}"] = _clev(cote_cp, p_close)


class JournalEvaluations:
    def __init__(self, path: str):
        self.path = path
        self.rows = _lire(path)
        self._index = {_cle(row): i for i, row in enumerate(self.rows)}

    def enregistrer(
        self,
        *,
        game_id,
        kickoff: str,
        match: str,
        exterieur: str,
        domicile: str,
        marche: str,
        pari: str,
        ligne,
        cote,
        p_brute,
        p_modele,
        edge,
        pris: bool = False,
    ) -> None:
        if _kickoff_passe(kickoff):
            return
        key = (str(game_id), str(pari))
        now = _maintenant()
        cote_s = f"{float(cote):.3f}"
        p_b = f"{float(p_brute):.4f}"
        p_m = f"{float(p_modele):.4f}"
        edge_s = f"{float(edge) * 100:.2f}"
        ligne_s = "" if ligne is None else str(ligne)
        minutes = _minutes_avant(kickoff)
        min_s = "" if minutes is None else f"{minutes:.1f}"
        if key in self._index:
            row = self.rows[self._index[key]]
            if row.get("Resultat") not in ("", "EN_ATTENTE", None):
                return
            row["Date_Derniere"] = now
            row["Cote_Derniere"] = cote_s
            row["P_Brute_Derniere"] = p_b
            row["P_Modele_Derniere"] = p_m
            row["Edge_Dernier"] = edge_s
            row["Min_Avant_Derniere"] = min_s
            _poser_checkpoints(row, minutes, cote_s, edge_s, p_m)
            if pris:
                row["Pris"] = "OUI"
            return
        row = {c: "" for c in COLONNES}
        row.update({
            "Date_Premiere": now,
            "Date_Derniere": now,
            "GameID": str(game_id),
            "Kickoff": kickoff or "",
            "Match": match,
            "Exterieur": exterieur,
            "Domicile": domicile,
            "Marche": marche,
            "Pari": pari,
            "Ligne": ligne_s,
            "Cote_Premiere": cote_s,
            "Cote_Derniere": cote_s,
            "P_Brute_Premiere": p_b,
            "P_Brute_Derniere": p_b,
            "P_Modele_Premiere": p_m,
            "P_Modele_Derniere": p_m,
            "Edge_Premier": edge_s,
            "Edge_Dernier": edge_s,
            "Min_Avant_Premiere": min_s,
            "Min_Avant_Derniere": min_s,
            "Pris": "OUI" if pris else "NON",
            "Cote_Fermeture": "",
            "P_Close_Novig": "",
            "CLV": "",
            "CLEV": "",
            "CLV_OK": "NON",
            "Resultat": "EN_ATTENTE",
        })
        _poser_checkpoints(row, minutes, cote_s, edge_s, p_m)
        self._index[key] = len(self.rows)
        self.rows.append(row)

    def marquer_pris(self, game_id, pari: str) -> None:
        idx = self._index.get((str(game_id), str(pari)))
        if idx is not None:
            self.rows[idx]["Pris"] = "OUI"

    def actualiser_cloture(self, game_id, pari: str, cote_close, p_close=None, minutes_avant=None) -> None:
        idx = self._index.get((str(game_id), str(pari)))
        if idx is None:
            return
        row = self.rows[idx]
        if row.get("Resultat") not in ("", "EN_ATTENTE", None):
            return
        cote = _fnum(cote_close)
        if cote is None or cote <= 1.0:
            return
        row["Cote_Fermeture"] = f"{cote:.3f}"
        p = _fnum(p_close)
        row["P_Close_Novig"] = "" if p is None else f"{p:.4f}"
        row["CLV"] = _clv(row.get("Cote_Premiere"), cote)
        row["CLEV"] = _clev(row.get("Cote_Premiere"), p)
        proche = minutes_avant is None or float(minutes_avant) <= CLV_OK_MAX_MIN
        row["CLV_OK"] = "OUI" if row["CLV"] and proche else "NON"
        _clev_checkpoints(row)

    def regler(self, settle_fn) -> int:
        n = 0
        for row in self.rows:
            if row.get("Resultat") not in ("", "EN_ATTENTE", None):
                continue
            try:
                res = settle_fn(row)
            except Exception:
                res = None
            if not res:
                continue
            row["Resultat"] = res.get("resultat") or "EN_ATTENTE"
            if res.get("score_ext") is not None:
                row["Score_Ext"] = str(res["score_ext"])
            if res.get("score_dom") is not None:
                row["Score_Dom"] = str(res["score_dom"])
            n += 1
        return n

    def sauver(self) -> None:
        _ecrire(self.path, self.rows)


def publier_evaluations(path: str) -> None:
    if not path or not os.path.isfile(path):
        return
    if not os.path.isdir(PA_DATA_DIR):
        return
    dest = os.path.join(PA_DATA_DIR, os.path.basename(path))
    if os.path.abspath(path) == os.path.abspath(dest):
        return
    Path(dest).write_bytes(Path(path).read_bytes())


def preparer_calibration_evaluations(df):
    """DataFrame p_model / p_brut / outcome pour les lignes réglées hors push."""
    import pandas as pd

    if df is None or df.empty:
        return pd.DataFrame()
    need = {"Resultat", "P_Modele_Derniere", "P_Brute_Derniere", "Marche"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    out = df.copy()
    out["Resultat"] = out["Resultat"].astype(str).str.upper()
    out = out[out["Resultat"].isin(["GAGNE", "PERDU"])].copy()
    if out.empty:
        return out
    out["p_model"] = pd.to_numeric(out["P_Modele_Derniere"], errors="coerce")
    out["p_brut"] = pd.to_numeric(out["P_Brute_Derniere"], errors="coerce")
    out["outcome"] = (out["Resultat"] == "GAGNE").astype(float)
    out["Categorie"] = out["Marche"]
    out = out[out["p_model"].between(0.05, 0.95)]
    return out
