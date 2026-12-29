"""
Score / règles chasseur de CLV + walk-forward.

Pas de sklearn : score empirique par segment (mean CLV historique)
+ filtre règles (tier, bande cote, marché).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES = ROOT / "foot_clv" / "data" / "clv_rules.json"
DEFAULT_REPORT = ROOT / "foot_clv" / "data" / "clv_backtest_report.txt"

# Défauts baseline (ajustés après analyse)
# Empirique H-24 vs close : bande 1.90–2.40 (surtout 2.10–2.40) = meilleure CLV
DEFAULT_COTE_MIN = 1.90
DEFAULT_COTE_MAX = 2.40
DEFAULT_MIN_SEGMENT_N = 80
DEFAULT_SCORE_MIN = 0.003  # E[CLV] segment ≥ +0.30 %


def _segment_key(row) -> tuple:
    return (
        str(row.get("tier", "Mid")),
        str(row.get("market", "")),
        str(row.get("cote_band", "")),
        str(row.get("h_band", "")),
    )


def fit_segment_scores(
    train: pd.DataFrame,
    min_n: int = DEFAULT_MIN_SEGMENT_N,
) -> dict[str, dict]:
    """Mean CLV / %pos par (tier, market, cote_band, h_band)."""
    g = train.groupby(["tier", "market", "cote_band", "h_band"], dropna=False)
    out = {}
    for key, sub in g:
        n = len(sub)
        if n < min_n:
            continue
        sk = "|".join(str(x) for x in key)
        out[sk] = {
            "n": int(n),
            "clv_mean": float(sub["clv"].mean()),
            "pct_pos": float((sub["clv"] > 0).mean()),
        }
    return out


def score_row(row, segment_scores: dict[str, dict]) -> float:
    key = "|".join(
        str(x)
        for x in (row.get("tier"), row.get("market"), row.get("cote_band"), row.get("h_band"))
    )
    info = segment_scores.get(key)
    if not info:
        return float("nan")
    return float(info["clv_mean"])


def apply_baseline_mask(
    df: pd.DataFrame,
    cote_min: float = DEFAULT_COTE_MIN,
    cote_max: float = DEFAULT_COTE_MAX,
    markets: tuple[str, ...] = ("spreads", "totals"),
    tiers_ok: tuple[str, ...] | None = None,
    ligue_ids_ok: set[int] | None = None,
) -> pd.Series:
    m = df["market"].isin(markets)
    m &= df["cote_h24"].between(cote_min, cote_max, inclusive="both")
    if tiers_ok is not None:
        m &= df["tier"].isin(tiers_ok)
    if ligue_ids_ok is not None:
        m &= df["ligue_id"].isin(ligue_ids_ok)
    return m


def discover_positive_pockets(
    df: pd.DataFrame,
    min_n: int = 200,
    min_clv: float = 0.001,
    min_pct_pos: float = 0.33,
    cote_min: float = DEFAULT_COTE_MIN,
    cote_max: float = DEFAULT_COTE_MAX,
) -> pd.DataFrame:
    """Carte des poches (ligue × marché) où H-24 bat déjà le close (dans la bande cote)."""
    sub = df[df["cote_h24"].between(cote_min, cote_max, inclusive="both")]
    rows = []
    for (ligue_id, market), g in sub.groupby(["ligue_id", "market"]):
        n = len(g)
        if n < min_n:
            continue
        clv = float(g["clv"].mean())
        pct = float((g["clv"] > 0).mean())
        if clv >= min_clv and pct >= min_pct_pos:
            rows.append({
                "ligue_id": int(ligue_id),
                "ligue": g["ligue"].iloc[0],
                "tier": g["tier"].iloc[0],
                "market": market,
                "n": n,
                "clv_mean": clv,
                "pct_pos": pct,
            })
    if not rows:
        return pd.DataFrame(
            columns=["ligue_id", "ligue", "tier", "market", "n", "clv_mean", "pct_pos"]
        )
    return pd.DataFrame(rows).sort_values("clv_mean", ascending=False)


def walk_forward_backtest(
    df: pd.DataFrame,
    score_min: float = DEFAULT_SCORE_MIN,
    cote_min: float = DEFAULT_COTE_MIN,
    cote_max: float = DEFAULT_COTE_MAX,
    min_segment_n: int = DEFAULT_MIN_SEGMENT_N,
    holdout_saison_min: int | None = None,
) -> dict:
    """
    Walk-forward par saison : fit segments sur saisons < S, test sur S.
    Sélection : baseline mask + score_segment >= score_min.
    """
    df = df.copy()
    df = df.sort_values("date")
    saisons = sorted(int(s) for s in df["saison"].dropna().unique())
    if holdout_saison_min is None and len(saisons) >= 2:
        holdout_saison_min = saisons[-2]  # 2 dernières saisons en test cumulé report

    picks = []
    fold_stats = []

    for i, saison in enumerate(saisons):
        if i == 0:
            continue
        train = df[df["saison"] < saison]
        test = df[df["saison"] == saison]
        if train.empty or test.empty:
            continue
        scores = fit_segment_scores(train, min_n=min_segment_n)
        # Poches ligue positives sur train
        pockets = discover_positive_pockets(
            train, min_n=150, min_clv=0.001, min_pct_pos=0.33,
            cote_min=cote_min, cote_max=cote_max,
        )
        ligue_ok = set(pockets["ligue_id"].astype(int)) if not pockets.empty else set()

        mask = apply_baseline_mask(
            test, cote_min=cote_min, cote_max=cote_max, ligue_ids_ok=ligue_ok or None
        )
        sub = test.loc[mask].copy()
        if sub.empty:
            fold_stats.append({"saison": saison, "n": 0})
            continue
        sub["score"] = sub.apply(lambda r: score_row(r, scores), axis=1)
        taken = sub[sub["score"].notna() & (sub["score"] >= score_min)]
        # 1 pick max / fixture / market (meilleur score)
        if not taken.empty:
            taken = (
                taken.sort_values("score", ascending=False)
                .groupby(["fixture_id", "market"], as_index=False)
                .head(1)
            )
        n = len(taken)
        if n == 0:
            fold_stats.append({"saison": saison, "n": 0})
            continue
        st = {
            "saison": saison,
            "n": n,
            "clv_mean": float(taken["clv"].mean()),
            "pct_pos": float((taken["clv"] > 0).mean()),
            "clv_med": float(taken["clv"].median()),
        }
        fold_stats.append(st)
        taken = taken.copy()
        taken["fold_saison"] = saison
        picks.append(taken)

    all_picks = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()
    overall = {}
    if not all_picks.empty:
        overall = {
            "n": len(all_picks),
            "clv_mean": float(all_picks["clv"].mean()),
            "pct_pos": float((all_picks["clv"] > 0).mean()),
            "clv_med": float(all_picks["clv"].median()),
        }

    # Fit final sur tout (pour live rules export)
    full_scores = fit_segment_scores(df, min_n=min_segment_n)
    full_pockets = discover_positive_pockets(
        df, min_n=200, min_clv=0.001, min_pct_pos=0.33,
        cote_min=cote_min, cote_max=cote_max,
    )

    return {
        "folds": fold_stats,
        "overall": overall,
        "segment_scores": full_scores,
        "pockets": full_pockets,
        "picks": all_picks,
        "params": {
            "score_min": score_min,
            "cote_min": cote_min,
            "cote_max": cote_max,
            "min_segment_n": min_segment_n,
        },
    }


def export_rules(result: dict, path: Path = DEFAULT_RULES) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pockets = result.get("pockets")
    payload = {
        "params": result["params"],
        "overall_wf": result.get("overall") or {},
        "folds": result.get("folds") or [],
        "segment_scores": result.get("segment_scores") or {},
        "ligues_ok": (
            sorted(int(x) for x in pockets["ligue_id"].unique())
            if pockets is not None and not pockets.empty
            else []
        ),
        "pockets": (
            pockets.to_dict(orient="records")
            if pockets is not None and not pockets.empty
            else []
        ),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_rules(path: Path = DEFAULT_RULES) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_report(df: pd.DataFrame, result: dict) -> str:
    lines = []
    def out(s=""):
        lines.append(s)

    out("=" * 72)
    out("FOOT CLV — CARTE H-24 vs CLOSE + WALK-FORWARD")
    out("=" * 72)
    out(f"Échantillon joint : N={len(df):,}")
    out(
        f"Global brut (toutes lignes) : CLV={df['clv'].mean()*100:+.3f}%  "
        f"pct_pos={100*(df['clv']>0).mean():.1f}%"
    )
    out("")
    out("-" * 72)
    out("1) PAR TIER")
    out("-" * 72)
    for tier, g in df.groupby("tier"):
        out(
            f"  {tier:<6} N={len(g):6d}  CLV={g['clv'].mean()*100:+.3f}%  "
            f"pct+={100*(g['clv']>0).mean():.1f}%"
        )

    out("")
    out("-" * 72)
    out("2) PAR MARCHÉ")
    out("-" * 72)
    for mk, g in df.groupby("market"):
        out(
            f"  {mk:<8} N={len(g):6d}  CLV={g['clv'].mean()*100:+.3f}%  "
            f"pct+={100*(g['clv']>0).mean():.1f}%"
        )

    out("")
    out("-" * 72)
    out("3) PAR BANDE DE COTE")
    out("-" * 72)
    for band, g in df.groupby("cote_band"):
        out(
            f"  {band:<12} N={len(g):6d}  CLV={g['clv'].mean()*100:+.3f}%  "
            f"pct+={100*(g['clv']>0).mean():.1f}%"
        )

    pockets = result.get("pockets")
    out("")
    out("-" * 72)
    out("4) POCHES LIGUE×MARCHÉ (bande cote, CLV≥0.1%, pct+≥33%, n≥200)")
    out("-" * 72)
    if pockets is None or pockets.empty:
        out("  (aucune)")
    else:
        out(f"  {'Ligue':<18} {'Mkt':<8} {'N':>6} {'CLV':>8} {'pct+':>7}")
        for r in pockets.itertuples():
            out(
                f"  {str(r.ligue)[:18]:<18} {r.market:<8} {r.n:6d} "
                f"{r.clv_mean*100:+7.3f}% {r.pct_pos*100:6.1f}%"
            )

    out("")
    out("-" * 72)
    out("5) WALK-FORWARD (baseline + score segment)")
    out("-" * 72)
    params = result.get("params") or {}
    out(f"  params: {params}")
    for f in result.get("folds") or []:
        if f.get("n", 0) == 0:
            out(f"  saison {f['saison']}: 0 pick")
            continue
        out(
            f"  saison {f['saison']}: N={f['n']:4d}  CLV={f['clv_mean']*100:+.3f}%  "
            f"pct+={f['pct_pos']*100:.1f}%"
        )
    ov = result.get("overall") or {}
    if ov:
        out(
            f"  OVERALL WF: N={ov['n']}  CLV={ov['clv_mean']*100:+.3f}%  "
            f"pct+={ov['pct_pos']*100:.1f}%"
        )
    else:
        out("  OVERALL WF: aucun pick")

    out("")
    out("Critère go paper : CLV moy > 0 et pct+ nettement > 50%.")
    return "\n".join(lines)


def decide_live_candidate(
    *,
    ligue_id: int,
    market: str,
    cote: float,
    h_val: float,
    rules: dict,
    steam_move_pct: float | None = None,
    steam_avec_nous: bool = False,
) -> tuple[bool, float, str]:
    """
    Décision live v0.
    Retourne (prendre, score, raison).
    """
    params = rules.get("params") or {}
    cote_min = float(params.get("cote_min", DEFAULT_COTE_MIN))
    cote_max = float(params.get("cote_max", DEFAULT_COTE_MAX))
    score_min = float(params.get("score_min", DEFAULT_SCORE_MIN))
    ligues_ok = set(rules.get("ligues_ok") or [])

    if ligues_ok and int(ligue_id) not in ligues_ok:
        return False, float("nan"), "ligue_hors_poche"
    if not (cote_min <= cote <= cote_max):
        return False, float("nan"), "cote_hors_bande"
    if market not in ("spreads", "totals"):
        return False, float("nan"), "market_invalide"

    from foot_clv.proxies import cote_band, h_abs_band, tier_ligue

    tier = tier_ligue(ligue_id)
    key = "|".join(
        [tier, market, cote_band(cote), h_abs_band(abs(float(h_val)))]
    )
    seg = (rules.get("segment_scores") or {}).get(key)
    if not seg:
        return False, float("nan"), "segment_inconnu"
    score = float(seg["clv_mean"])
    if score < score_min:
        return False, score, f"score_bas({score:.4f}<{score_min})"

    # Steam : si move contre nous fort → skip ; avec nous → bonus informatif
    if steam_move_pct is not None and not steam_avec_nous and steam_move_pct <= -0.025:
        return False, score, "steam_contre"
    if steam_avec_nous and steam_move_pct is not None and steam_move_pct >= 0.01:
        return True, score + 0.001, "ok_steam_avec"
    return True, score, "ok"
