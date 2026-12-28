# Script Unders NHL — points reportés à l'intersaison

Ces points ne doivent pas être mis en place pendant la saison en cours.
Les points 1 et 2 du modèle sont traités à part : réduire le poids d'un taux 2X calculé sur peu de matchs, puis calibrer la probabilité sur les alertes réglées.

## Reporté

3. Comparer la cote à la probabilité sans marge, pas seulement à une côte min. Le journal calcule déjà la CLEV. Le modèle pourrait exiger un edge contre la probabilité fair Pinnacle, plutôt que seulement `Pinnacle ≥ côte min`.

4. Tester le signal après deux overs, pas seulement après un seul. Aujourd'hui, une série de deux overs ou plus ne déclenche rien. Il faut le mesurer avant de l'ajouter.

5. Séparer l'effet gardiens du reste du modèle. Le décalage GSAx vient du modèle sniper, puis il est ajouté à une probabilité Script Betting. Vérifier sur les alertes réglées si ce décalage améliore vraiment la CLEV.

6. Ne plus prendre le minimum des deux équipes comme seule probabilité de match. Ce minimum est prudent, mais ce n'est pas une vraie probabilité que le total du match passe sous la ligne.
