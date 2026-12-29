# Sources de recherche — paris sportifs

Fichier de reprise. Créé le 29 décembre 2026 pour analyser ces sources au retour.

Objectif : trouver des études mathématiques utiles, en tirer des idées pour les scripts, puis tester si elles seraient vraiment efficaces dans les méthodes déjà en place (Dixon-Coles, shrink Pinnacle, CLV / CLEV, Shin, Brier, Kelly fractionné).

## Comment reprendre

1. Ouvrir ce fichier.
2. Choisir une source dans la liste de lecture.
3. La passer au filtre :
   - bat-elle la clôture, ou seulement un prix d'ouverture / un book mou ?
   - test hors échantillon, walk-forward, plusieurs saisons ?
   - le gain survit-il à la marge et à la CLEV ?
   - l'idée est-elle déjà dans les scripts, sous un autre nom ?
   - peut-on la rejouer sur football-data, les snapshots, ou les journaux paper ?

Priorité suggérée au retour :
1. Open Family Office (2026) — CLV et profit
2. Buchdahl — Wisdom of the Crowd
3. Test xG vs Dixon-Coles vs clôture Pinnacle
4. Walsh & Joshi (2024) — calibration vs accuracy
5. Štrumbelj (2014) — Shin vs normalisation

## Où chercher

- [Google Scholar](https://scholar.google.com/) : point de départ. Chercher en anglais, par exemple `football betting market efficiency closing odds`, `Dixon Coles`, `Shin probabilities`, `NHL expected goals`.
- [arXiv](https://arxiv.org/) : prépublications gratuites, souvent stats / ML.
- [RePEc / IDEAS](https://ideas.repec.org/) : économie du sport et efficience des marchés.
- [SSRN](https://www.ssrn.com/) : working papers récents, qualité inégale.
- Journaux utiles :
  - [International Journal of Forecasting](https://www.sciencedirect.com/journal/international-journal-of-forecasting)
  - [Journal of Sports Economics](https://journals.sagepub.com/home/jse)
  - [Journal of Quantitative Analysis in Sports](https://www.degruyter.com/journal/key/jqas/html)
  - [Journal of Sports Analytics](https://www.iospress.com/catalog/journals/journal-of-sports-analytics)
- Données pour rejouer une idée : [football-data.co.uk](https://football-data.co.uk/downloadm.php) (résultats + cotes, clôture Pinnacle depuis 2012/13).

Requêtes Scholar utiles :
- `football betting market efficiency closing odds`
- `Dixon Coles football scores`
- `Shin probabilities betting odds`
- `closing line value betting profit`
- `NHL expected goals betting market`
- `tennis Elo betting market efficiency`
- `NBA point spread market efficiency`
- `sports betting model calibration Brier`

## Données

| Source | Usage | Lien |
|---|---|---|
| football-data.co.uk | Résultats + cotes européennes, clôture Pinnacle | https://football-data.co.uk/downloadm.php |
| Notes colonnes | Clé des CSV | https://football-data.co.uk/notes.txt |
| MoneyPuck | xG NHL déjà utilisé dans le projet | https://moneypuck.com/ |
| Sackmann tennis | Matchs ATP déjà dans `data/tennis/sackmann/` | https://github.com/JeffSackmann/tennis_atp |

## Liste de lecture

### Foot — modèles de score

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Maher 1982 | Modelling association football scores | http://www.90minut.pl/misc/maher.pdf | Base Poisson attaque / défense |
| Dixon & Coles 1997 | Modelling association football scores and inefficiencies in the football betting market | https://doi.org/10.1111/1467-9876.00065 — PDF : https://www.ajbuckeconbikesail.net/wkpapers/Airports/MVPoisson/soccer_betting.pdf | Modèle déjà utilisé dans le sniper foot |

### Prix juste, marge, biais favori / outsider

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Shin 1992 | Prices of State Contingent Claims with Insider Traders, and the Favourite-Longshot Bias | https://doi.org/10.2307/2234526 | Base du dévig Shin déjà dans `odds_devig.py` |
| Štrumbelj 2014 | On determining probability forecasts from betting odds | https://doi.org/10.1016/j.ijforecast.2014.02.008 | Shin vs normalisation simple |
| Buchdahl 2017 | The Wisdom of the Crowd (updated) | https://football-data.co.uk/The_Wisdom_of_the_Crowd_updated.pdf | Dévig, Pinnacle comme référence, value vs books mous |
| Buchdahl | Wisdom of the Crowd — blog | https://football-data.co.uk/blog/wisdom_of_the_crowd.php | Version courte |
| Buchdahl | True expected profit of Wisdom of the Crowd | https://football-data.co.uk/blog/wisdom_of_crowd_betting_system_closing_odds.php | Yield vs clôture |

### CLV / CLEV / efficience

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Sackfield 2026 | Does Closing Line Value Predict Betting Profit? | https://open-familyoffice.com/research/closing-line-value/index.html — PDF : http://open-familyoffice.com/research/closing-line-value/paper.pdf | CLV hors marge vs ROI, Shin vs proportionnel |
| Buchdahl | The Efficiency of the Pinnacle.com Closing Line | https://football-data.co.uk/blog/pinnacle_efficiency.php | Clôture Pinnacle comme juge |
| Buchdahl | Steamers and Drifters Revisited | https://football-data.co.uk/blog/steamers_drifters_revisited.php | Mouvements de cotes vs efficience |
| Angelini & De Angelis 2019 | Efficiency of online football betting markets | https://doi.org/10.1016/j.ijforecast.2018.07.008 | 41 books, 11 ligues |
| Winkelmann et al. 2024 | Are Betting Markets Inefficient? | https://doi.org/10.1177/15270025231204997 | Inefficiences souvent non persistantes |
| SSRN 2026 | Calibrating Expected Goals vs Pinnacle closing lines | https://doi.org/10.2139/ssrn.7549503 | xG vs Dixon-Coles vs clôture |

### Calibration

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Walsh & Joshi 2024 | Machine learning for sports betting: accuracy or calibration? | https://doi.org/10.1016/j.mlwa.2024.100539 | Calibration plus utile que l'accuracy |
| arXiv 2021 | Verification of probability forecasts for football outcomes | https://arxiv.org/abs/2106.14345 | Décomposition du Brier |

### NHL

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Macdonald | An Expected Goals Model for Evaluating NHL Teams and Players | https://hockeyanalytics.com/Research_files/NHL-Expected-Goals-Brian-Macdonald.pdf | Base xG hockey |
| Woodland & Woodland 2010 | Market Efficiency and the NHL totals betting market | https://accessecon.com/Pubs/EB/2010/Volume30/EB-10-V30-I4-P287.pdf | Biais Under des totaux, à retester |
| Gandar, Zuber, Johnson 2004 | Reexamination of the Efficiency of the Betting Market on NHL Games | https://doi.org/10.1177/1527002503257208 | Efficience moneyline NHL |

### Tennis

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| JQAS 2020 | How well do Elo-based ratings predict professional tennis matches? | https://doi.org/10.1515/jqas-2019-0110 | Elo vs cotes, Brier, calibration |
| Angelini et al. 2022 | Weighted Elo rating for tennis match predictions | https://doi.org/10.1016/j.ejor.2021.04.011 — PDF : https://cris.unibo.it/bitstream/11585/821483/2/Weighted%20ELO%20rating%20predictions%20in%20tennis.pdf | WElo |
| Journal of Sports Analytics | Sports prediction and betting models in the machine learning age: tennis | https://content.iospress.com/articles/journal-of-sports-analytics/jsa200463 | Marché tennis largement efficient |
| Lyócsa & Výrost 2018 | To bet or not to bet: tennis betting market efficiency | https://doi.org/10.1080/00036846.2017.1394973 | Data-snooping |

### NBA

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| MDPI 2026 | Uncertainty-Aware Machine Learning for NBA Forecasting | https://www.mdpi.com/2078-2489/17/1/56 | Calibration NBA, spreads plus efficients que moneylines |

### Mouvements de dernière heure / compos

| Réf | Titre | Lien | Pourquoi |
|---|---|---|---|
| Pinnacle Terminal 2026 | Why Do Odds Change Before Kick-Off? | https://pinnacleterminal.io/blog/odds-movement-before-kick-off | Dernière heure, compos, marge |
| Typ.pl 2026 | Kiedy kursy przestają się ruszać? | https://typ.pl/baza-wiedzy/statystyka/kiedy-kursy-przestaja-sie-ruszac | 7 796 matchs, timing du mouvement |
| Mysports.AI 2026 | Soccer Lineups: Do Odds Move Right Away? | https://mysports.ai/en/research/soccer-lineups-odds/ | Réaction aux compos |
| OddsPapi 2026 | Soft Book Lag | https://oddspapi.io/blog/soft-book-lag-pinnacle/ | Retard des books mous vs Pinnacle |
| OddsPapi 2026 | How Often Do Odds APIs Update? | https://oddspapi.io/blog/how-often-odds-apis-update/ | Cadence Pinnacle vs bet365 |

## Fichiers déjà sauvegardés

PDF dans `recherche_paris/pdf/` :
- `buchdahl_wisdom_of_the_crowd_updated.pdf`
- `dixon_coles_1997.pdf`
- `maher_1982.pdf`
- `sackfield_2026_clv_profit.pdf`
- `macdonald_nhl_xg.pdf`
- `woodland_2010_nhl_totals.pdf`

Textes extraits dans `recherche_paris/textes/` :
- `buchdahl_wisdom_of_the_crowd_updated.txt`
- `dixon_coles_1997.txt`
- `maher_1982.txt`
- `sackfield_2026_clv_profit.txt`
- `macdonald_nhl_xg.txt`
- `angelini_2022_weighted_elo_tennis.txt` (PDF original bloqué en 403, texte conservé)

Les autres papiers restent en lien DOI / éditeur dans les tableaux ci-dessus.

## Points déjà tranchés dans les échanges du 29 décembre 2026

- Pour la rentabilité long terme, juger la **CLEV** (CLV hors marge), pas seulement la CLV brute.
- La dernière heure bouge vraiment ; ce n'est pas surtout de l'arbitrage.
- La clôture reste le bon juge, même après les compos.
- Buchdahl : Pinnacle dévigué comme référence ; ne pas prendre un book soft comme prix juste.
- Un yield de quelques pourcents demande beaucoup de volume.

## Idées à tester plus tard

### À tester seulement — ne pas brancher tout de suite dans les snipers

1. **Comparatif de méthodes de dévig sur les marchés 2 issues**
   - Marchés : AH / totaux foot, tennis, NBA, MLB, NHL.
   - Méthodes à comparer : Shin (déjà dans `odds_devig.py`), proportionnel, et éventuellement une variante « marge selon la cote » inspirée de Buchdahl.
   - Données : snapshots foot, journaux paper, clôtures Pinnacle.
   - Juger avec CLEV, Brier, et calibration favoris / outsiders.
   - Ne changer la méthode live que si le comparatif est net.

2. **Module séparé « meilleur prix vs Pinnacle fair »**
   - Idée Buchdahl / Wisdom of the Crowd : prix juste = Pinnacle dévigué ; pari = meilleur prix ailleurs s'il bat ce prix juste.
   - Bot ou script **séparé**, pas une rustine du Dixon-Coles ni du sniper actuel.
   - À tester hors ligne d'abord : volume, CLEV, stale prices, limites de compte.
   - Ne pas fusionner avec le sniper tant que le test n'est pas concluant.

### Autres pistes

- Relire l'étude CLV 2026 contre les journaux paper.
- Tester xG vs Dixon-Coles vs clôture Pinnacle sur football-data.
