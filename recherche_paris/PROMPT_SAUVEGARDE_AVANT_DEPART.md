# Prompt — sauvegarde avant départ

Copier-coller tout le bloc ci-dessous dans un nouveau chat, avant de partir.

```text
Avant mon départ, fais la sauvegarde minimale du projet. Tu as mon autorisation explicite pour commit ET push. Ne fais rien d'autre.

Contexte :
- Dépôt local : C:\Users\PC\Desktop\script paris sportif dashboard
- Remote : GitHub chienblancFR/Sniper_Sports
- Branche actuelle probable : cursor/script-unders-watch-followup-f275
- Les secrets sont dans env/*.env et ne doivent JAMAIS être commités ni pushés
- Un jeton GitHub a déjà été exposé dans l'URL du remote. Ne l'affiche jamais, ne le recopie jamais, ne le mets jamais dans un commit, un log, ou ta réponse

Objectif :
1. Commit + push du travail local important
2. Copie des env/*.env dans un endroit sûr, hors Git
3. Nettoyage de l'URL Git et révocation du jeton exposé

Protocole obligatoire :

A. Inventaire
- git status
- git diff
- git log -8 --oneline
- git remote -v, mais masque tout identifiant / jeton dans ta réponse
- Liste les fichiers env/*.env sans afficher leur contenu

B. Commit du travail important
- Inclus uniquement le travail utile du projet : scripts, dashboards, tests, env/*.example, recherche_paris/, foot_clv/ s'il fait partie du travail, docs utiles
- N'inclus PAS : .env, env/*.env, secrets, backtest_data.db*, bases SQLite, logs, caches, fichiers temporaires, journaux gitignorés, tokens
- S'il y a un doute sur un fichier, laisse-le de côté et dis-le
- Fais un ou plusieurs commits clairs, style impératif, focus sur le why
- Ne pas utiliser --amend, --no-verify, ni force push
- Ne pas modifier git config

C. Push
- Push la branche courante vers origin
- Si d'autres branches locales sont en avance sur origin, liste-les et pousse-les aussi, sauf si c'est dangereux
- Pas de force push
- Vérifie ensuite git status et que la branche n'est plus en avance

D. Copie des secrets hors Git
- Copie env/*.env vers un dossier hors du dépôt, par exemple :
  C:\Users\PC\Documents\sauvegarde-sniper-env-YYYYMMDD
- Ne copie pas ces fichiers dans le dépôt, ni dans GitHub, ni dans un chat
- Vérifie que la copie existe et que le nombre de fichiers correspond
- Dis-moi le chemin exact de la copie, sans afficher le contenu
- Rappelle-moi de recopier aussi cette sauvegarde sur une clé USB ou un cloud privé avant de partir

E. Jeton GitHub exposé
- Retire le jeton de l'URL du remote origin, pour que l'URL redevienne https://github.com/chienblancFR/Sniper_Sports.git
- Vérifie avec git remote -v, en masquant tout secret s'il en restait
- Tu ne peux pas révoquer le jeton à ma place : donne-moi les étapes exactes pour le révoquer sur GitHub (Settings → Developer settings → Personal access tokens), puis pour reconnecter GitHub proprement
- Après révocation, un push pourra redemander une authentification : dis-le-moi

F. Contrôle final
Réponds avec :
- commits créés
- branches poussées
- fichiers volontairement laissés de côté
- chemin de la copie env
- remote nettoyé : oui/non
- ce que je dois encore faire moi-même, surtout la révocation du jeton et la copie USB/cloud

Ne commit pas les secrets. Ne push pas les secrets. N'affiche aucun secret.
```
