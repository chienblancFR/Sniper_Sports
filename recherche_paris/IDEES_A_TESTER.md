# Idées à tester au retour

Sauvegardé le 29 décembre 2026. Rien n'est branché dans les snipers.

## 1. Comparatif de méthodes de dévig — marchés 2 issues

À tester seulement.

Comparer, sur les marchés à deux issues (AH / totaux foot, tennis, NBA, MLB, NHL) :

- Shin, déjà utilisé dans `odds_devig.py`
- dévig proportionnel
- éventuellement une variante « marge selon la cote », dans l'esprit de Buchdahl

Données : snapshots foot, journaux paper, clôtures Pinnacle.

Critères : CLEV, Brier, calibration favoris / outsiders.

Ne changer la méthode live que si le comparatif est net.

## 2. Module séparé « meilleur prix vs Pinnacle fair »

À tester seulement, et seulement comme module séparé.

- Prix juste = Pinnacle dévigué
- Pari = meilleur prix ailleurs s'il bat ce prix juste
- Hors ligne d'abord : volume, CLEV, prix isolés / stale, limites de compte
- Ne pas l'ajouter au sniper actuel ni au Dixon-Coles tant que le test n'est pas concluant

## Reprise

Voir aussi `SOURCES.md`.
