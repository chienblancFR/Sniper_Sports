"""Consolide les ligues déjà tunées (CLV 2021-2025) dans foot_params_tuned.json."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from backtest_football import CHAMPIONNATS
from foot_params import save_tuned_params

NOM_TO_ID = {l["nom"]: l["id"] for l in CHAMPIONNATS}
NOM_TO_ID["Super Lig"] = 203

DONE_LINE = re.compile(
    r"(.+?) : n_prior=(\d+) rho=([-\d.]+) xg_hl=(\d+)j dc_hl=(\d+)j dc_blend=([\d.]+) "
    r"\(CLV=\+([-\d.]+) \(n=(\d+)\)"
)


def parse_tune_lines(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in DONE_LINE.finditer(text):
        nom = m.group(1).strip().lstrip("\ufeff").strip()
        # enlever préfixe emoji/corrompu
        for key in NOM_TO_ID:
            if key in nom or nom.endswith(key):
                nom = key
                break
        lid = NOM_TO_ID.get(nom)
        if not lid:
            continue
        out[lid] = {
            "nom": nom,
            "n_prior": int(m.group(2)),
            "rho": float(m.group(3)),
            "xg_half_life_days": int(m.group(4)),
            "dc_half_life_days": int(m.group(5)),
            "dc_xg_blend": float(m.group(6)),
            "mean_clv": float(m.group(7)),
            "n_clv": int(m.group(8)),
        }
    return out


def load_partial(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in data.items():
        if k == "_meta" or not isinstance(v, dict):
            continue
        lid = int(k)
        out[lid] = {kk: vv for kk, vv in v.items() if kk != "nom"}
        out[lid]["nom"] = v.get("nom", "?")
    return out


def main():
    root = Path(__file__).resolve().parent
    sources = [
        root / "tune_clv_partial_2021_2025.json",
        root / "tune_clv_2021_2025_terminal_backup.txt",
        Path(r"C:\Users\PC\.cursor\projects\c-Users-PC-Desktop-script-paris-sportif-dashboard\terminals\2.txt"),
    ]

    merged: dict[int, dict] = {}
    for p in sources:
        chunk = load_partial(p) if p.suffix == ".json" else parse_tune_lines(p)
        merged.update(chunk)

    # Compléter depuis foot_params_tuned.json (sauvegardes auto après chaque --ligue)
    current = json.loads((root / "foot_params_tuned.json").read_text(encoding="utf-8"))
    id_to_nom = {l["id"]: l["nom"] for l in CHAMPIONNATS}
    for k, v in current.items():
        if k == "_meta" or not isinstance(v, dict):
            continue
        lid = int(k)
        if lid not in merged and v.get("mean_clv") is not None:
            merged[lid] = dict(v)
            merged[lid]["nom"] = id_to_nom.get(lid, "?")

    # Ligues du nouveau tune confirmées terminées (session 1 + reprise)
    NEW_TUNE_DONE = {140, 78, 88, 135, 94, 203, 113, 71, 61, 141, 39, 40, 253, 103}
    PENDING = {144: "Jupiler Pro", 136: "Serie B"}

    results = {
        lid: {k: v for k, v in merged[lid].items() if k != "nom"}
        for lid in NEW_TUNE_DONE
        if lid in merged
    }

    payload = {
        "_meta": {
            "status": "partial_complete",
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "metric": "mean_clv_ah_spreads",
            "ligues_tuned_new": len(results),
            "ligues_total": 16,
            "ligues_pending": [{"id": k, "nom": v} for k, v in PENDING.items()],
            "note": "14/16 ligues re-tunées CLV 2021-2025. Jupiler Pro + Serie B = anciens params conservés.",
        },
        **{str(k): {**v, "nom": id_to_nom.get(k, "?")} for k, v in results.items()},
    }

    out_path = root / "tune_clv_complete_2021_2025.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    path = save_tuned_params(results, metric="mean_clv_ah_spreads", merge_existing=True)
    print(f"OK - {len(results)} ligues enregistrees -> {path}")
    print(f"Backup detaille -> {out_path}")
    for lid in sorted(results):
        r = results[lid]
        print(
            f"  ✅ {id_to_nom[lid]:18} CLV={r['mean_clv']:+.4f} n={r.get('n_clv', '?')} "
            f"blend={r['dc_xg_blend']}"
        )
    print("\n⏳ Reste à tuner :")
    for lid, nom in PENDING.items():
        print(f"  • {nom}")


if __name__ == "__main__":
    main()
