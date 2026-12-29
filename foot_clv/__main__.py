"""CLI : python -m foot_clv [proxies|dataset|analyse|backtest|all]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_proxies(_args):
    from foot_clv.proxies import inventaire_proxies_texte

    text = inventaire_proxies_texte()
    out = ROOT / "foot_clv" / "data" / "proxies.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n→ {out}")


def cmd_dataset(args):
    from foot_clv.dataset import DEFAULT_CSV, DEFAULT_DB, build_clv_dataset, save_dataset

    db = Path(args.db) if args.db else DEFAULT_DB
    print(f"Build dataset depuis {db} …")
    df = build_clv_dataset(db)
    save_dataset(df)
    print(
        f"OK N={len(df):,}  CLV_moy={df['clv'].mean()*100:+.3f}%  "
        f"pct+={100*(df['clv']>0).mean():.1f}%  → {DEFAULT_CSV}"
    )


def cmd_backtest(args):
    from foot_clv.dataset import load_dataset
    from foot_clv.score import (
        DEFAULT_REPORT,
        DEFAULT_RULES,
        export_rules,
        format_report,
        walk_forward_backtest,
    )

    df = load_dataset()
    print(f"Dataset chargé N={len(df):,}")
    result = walk_forward_backtest(
        df,
        score_min=args.score_min,
        cote_min=args.cote_min,
        cote_max=args.cote_max,
        min_segment_n=args.min_n,
    )
    report = format_report(df, result)
    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT.write_text(report, encoding="utf-8")
    rules_path = export_rules(result, DEFAULT_RULES)
    print(report)
    print(f"\n→ rapport {DEFAULT_REPORT}")
    print(f"→ rules   {rules_path}")


def cmd_all(args):
    cmd_proxies(args)
    print()
    cmd_dataset(args)
    print()
    cmd_backtest(args)


def main():
    p = argparse.ArgumentParser(description="Foot CLV hunter — offline")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("proxies", help="Inventaire features BT/LIVE")
    d = sub.add_parser("dataset", help="Joindre H-24 / close → CSV")
    d.add_argument("--db", default=None)

    b = sub.add_parser("backtest", help="Carte poches + walk-forward")
    b.add_argument("--score-min", type=float, default=0.003)
    b.add_argument("--cote-min", type=float, default=1.90)
    b.add_argument("--cote-max", type=float, default=2.40)
    b.add_argument("--min-n", type=int, default=80)

    a = sub.add_parser("all", help="proxies + dataset + backtest")
    a.add_argument("--db", default=None)
    a.add_argument("--score-min", type=float, default=0.003)
    a.add_argument("--cote-min", type=float, default=1.90)
    a.add_argument("--cote-max", type=float, default=2.40)
    a.add_argument("--min-n", type=int, default=80)

    args = p.parse_args()
    {"proxies": cmd_proxies, "dataset": cmd_dataset, "backtest": cmd_backtest, "all": cmd_all}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
