"""
Rapport texte d'analyse de stratégie (CLV → résultats réels → simulateur de variance).

  python rapport_strategie.py --sport foot
  python rapport_strategie.py --sport all --out rapport_strategie.txt
  python rapport_strategie.py --sport nhl --csv journal_trading_nhl.csv --marge 0.03
"""
from __future__ import annotations

import argparse
import sys

import analyse_strategie as strat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sport", choices=(*strat.SPORTS, "all"), default="all")
    ap.add_argument("--csv", default=None, help="Journal à analyser (sinon fichier par défaut du sport)")
    ap.add_argument("--marge", type=float, default=None, help="Marge Pinnacle clôture (défaut selon sport)")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--depuis", default=None, help="Date min YYYY-MM-DD")
    ap.add_argument("--comparer-maj", action="store_true",
                    help="Bilan avant/après la mise à jour (version modèle vide vs renseignée)")
    ap.add_argument("--out", default=None, help="Fichier texte de sortie (sinon console)")
    args = ap.parse_args()

    if args.csv and args.sport == "all":
        ap.error("--csv requiert un --sport précis")
    sports = strat.SPORTS if args.sport == "all" else (args.sport,)
    blocs = []
    for sp in sports:
        brut = strat.charger_journal(sp, args.csv)
        d = strat.normaliser(brut, sp)
        if args.depuis and not d.empty:
            d = d[d["date"] >= args.depuis]
        if d.empty:
            blocs.append(f"=== {sp.upper()} === journal introuvable ou vide")
            continue
        unite = "€" if sp in ("nhl", "nba") else "U"
        if args.comparer_maj:
            blocs.append(strat.rapport_avant_apres(d, sp, marge=args.marge))
            _, apres = strat.decouper_maj(d)
            if not apres.empty:
                blocs.append(strat.rapport_texte(apres, sp, marge=args.marge, n_sims=args.sims, unite=unite))
            continue
        blocs.append(strat.rapport_texte(d, sp, marge=args.marge, n_sims=args.sims, unite=unite))
    texte = ("\n\n" + "─" * 70 + "\n\n").join(blocs)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(texte + "\n")
        print(f"Rapport écrit → {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(texte)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
