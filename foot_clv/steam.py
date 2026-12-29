"""Snapshots cotes pour proxy steam (live only)."""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "foot_clv_odds_history.json"


def _load(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def record_snapshot(
    match_id: str,
    market: str,
    side: str,
    h_val: float,
    cote: float,
    path: Path = DEFAULT_FILE,
    max_snapshots: int = 48,
) -> None:
    data = _load(path)
    key = f"{match_id}|{market}|{side}|{h_val:.3f}"
    bucket = data.setdefault(key, [])
    now = time.time()
    bucket.append({"ts": now, "cote": float(cote)})
    data[key] = bucket[-max_snapshots:]
    _save(path, data)


def evaluate_steam(
    match_id: str,
    market: str,
    side: str,
    h_val: float,
    cote_now: float,
    path: Path = DEFAULT_FILE,
    min_age_min: float = 45.0,
) -> dict:
    """
    Compare cote_now à un snapshot ≥ min_age_min.
    move_pct > 0 : cote a monté (contre le parieur si on a déjà pris — pour décision
    avant prise : move_pct < 0 = cote a baissé = argent sharp sur ce côté = avec nous).
    """
    data = _load(path)
    key = f"{match_id}|{market}|{side}|{h_val:.3f}"
    bucket = data.get(key) or []
    now = time.time()
    ref = None
    for snap in bucket:
        age_min = (now - float(snap["ts"])) / 60.0
        if age_min >= min_age_min:
            ref = snap
            break
    if not ref:
        return {"ok": False, "move_pct": 0.0, "avec_nous": False, "reference": None}
    ref_cote = float(ref["cote"])
    if ref_cote <= 1.0:
        return {"ok": False, "move_pct": 0.0, "avec_nous": False, "reference": ref_cote}
    move_pct = (cote_now - ref_cote) / ref_cote
    # Cote baisse → marché va vers ce côté → avec nous si on prend ce côté
    avec_nous = move_pct < 0
    return {
        "ok": True,
        "move_pct": float(move_pct),
        "avec_nous": avec_nous,
        "reference": ref_cote,
        "actuelle": float(cote_now),
    }
