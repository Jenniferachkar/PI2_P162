# Planning P162_T1 : de la réunion n°2 (02/12/2026) à la réunion n°3

Proposition de Jennifer (coordination), à valider avec toute l'équipe le 02/12. On le met à jour chaque semaine sur le chat Teams.

On part sur une réunion n°3 le mercredi 16 décembre 2026 (date à confirmer avec le tuteur le 02/12). Le compte rendu n°3 doit donc être envoyé vers le 13-14 décembre, soit quelques jours avant comme il l'a demandé. La semaine S7 sert de marge si la réunion est décalée.
Base de calcul : 10 h par étudiant et par semaine, donc 50 h par semaine pour l'équipe.

## 1. Planning par semaine

| Semaine | Jennifer | Mathias | Alexis | Ilyasse | Rayan | Objectif de fin de semaine |
|---|---|---|---|---|---|---|
| S5 (2-8 déc) | Réunion n°2 et son compte rendu ; fusion des PR sur `main` ; export Bloomberg complet (10 ans, indices + actions) si pas encore fait | Corrections après relecture ; version pondérée (`weighted=True`) testée | Monte Carlo complet (N = 500, 2000, 5000 ; 200 répétitions) avec les vrais estimateurs de Mathias | ACF/PACF et Ljung-Box sur toutes les séries Bloomberg | Fin de R/S, Lo, GPH, DFA | Tout le code est sur `main` et `pytest` passe |
| S6 (9-15 déc) | Assemblage du compte rendu n°3 et envoi au tuteur (13-14 déc) ; chargeur LOBSTER testé sur les fichiers d'exemple du site LOBSTER | Estimation de H sur fenêtres glissantes + sa partie du compte rendu | Variance asymptotique de a2, figures finales + sa partie du compte rendu | Régression log-log de l'ACF de \|r\| et r² + sa partie du compte rendu | Tableau comparatif de tous les estimateurs + sa partie du compte rendu | Compte rendu n°3 envoyé |
| S7 (16-22 déc) | Réunion n°3 (16/12) et son compte rendu ; export intraday Bloomberg (barres 5 min) | Suite selon les retours du tuteur | Suite selon les retours du tuteur | Suite selon les retours du tuteur | Ondelettes (si le temps) | Marge si la réunion est décalée |

En plus, chacun relit au moins une PR d'un collègue par semaine (environ 1 h). On choisit qui relit qui au début de la semaine selon les PR ouvertes.

## 2. Risques et plans B

| Risque | Ce qu'on fait pour l'éviter | Plan B si ça arrive quand même |
|---|---|---|
| Les données LOBSTER n'arrivent pas (annoncées pour novembre) | Le tuteur relance De Vinci ; on avance déjà tout sur les données journalières | On écrit le chargeur avec les fichiers d'exemple gratuits du site LOBSTER, et on regarde les hautes fréquences avec l'intraday Bloomberg |
| Accès à Bloomberg compliqué (salle occupée, identifiants génériques, limites d'export) | On fait les exports tôt dans la semaine, à deux, et on note la procédure (tickers, champs, dates) dans le README | On travaille sur les exports déjà faits et on décale l'intraday |
| Conflits Git ou code qui casse celui des autres | Un fichier et une branche par personne, PR obligatoire, `tests/test_structure.py` vérifie le contrat d'interface | Jennifer règle les conflits au moment de la fusion ; au pire on revient au commit d'avant |
| Disponibilité (alternance, partiels de décembre, vacances) | Chacun note ses heures chaque semaine, petit point sur Teams le lundi | On redistribue les tâches de la personne absente et on prévient le tuteur tôt |
| Les estimateurs donnent des résultats bizarres sur les vraies données (a1 pas valable si H > 3/4, queues lourdes, non-stationnarité) | On compare toujours a1, a2 et les méthodes de Rayan ; fenêtres glissantes | On montre seulement ce qui marche sur le fBm simulé et on explique au tuteur ce qui ne marche pas sur les données réelles |

## 3. Communication

- Avec le tuteur : chat Teams de l'équipe (les notifications du canal ne marchent pas chez lui). Un message dès que le compte rendu est à jour, au moins 2 jours avant chaque réunion.
- Entre nous : chat Teams pour l'organisation, GitHub (issues + PR) pour le code.
- Si on bloque : d'abord entre nous, puis le tuteur, ou le partenaire Thomas Verrier pour les questions de méthode (conventions de H et C, choix des données). Pour les articles, aller à la documentation de l'école en disant que c'est pour un PI² encadré par M. Pu.
