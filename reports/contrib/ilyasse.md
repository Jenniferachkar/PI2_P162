# Contribution individuelle — Ilyasse Dounia

## 1. Résumé
Le module calcule les autocorrélations et autocorrélations partielles.
Les bandes ponctuelles et le test de Ljung-Box complètent le diagnostic.
Le script analyse les rendements et trois proxys de volatilité.
Une simulation GARCH reproductible permet une première validation.
L'application aux données Bloomberg reste à réaliser après réception des fichiers.

## 2. Tableau des tâches
Budget prévisionnel du pack équipe, à confirmer individuellement ; aucune heure réelle ni preuve Git n'est attestée ici.

| Date (période prévue) | Tâche | Détail | Heures prévues | Preuve (commit ou PR) |
|---|---|---|---:|---|
| 07–20/11 | ACF/PACF | Calcul numérique | 7 | À compléter |
| 07–20/11 | Bandes et Ljung-Box | Inférence | 5 | À compléter |
| 14–27/11 | Application Bloomberg | Script ; données réelles en attente | 8 | À compléter |
| 21–27/11 | Figures | Interprétation | 5 | À compléter |
| 07–20/11 | Tests | Comparaison statsmodels | 3 | À compléter |
| 21/11–01/12 | Compte rendu | Méthodes et résultats | 5 | À compléter |
| 28/11–01/12 | Revue croisée | À confirmer | 2 | À compléter |

## 3. Explication détaillée
Pour une série centrée y, rho(k) = somme(y[t] y[t+k]) / somme(y[t]²). Le dénominateur commun correspond à l'estimateur non ajusté. La PACF utilise la récursion de Durbin-Levinson : le coefficient du dernier retard est obtenu en résolvant récursivement les équations de Yule-Walker. Les bandes ponctuelles sous bruit blanc sont ± z(1-alpha/2)/sqrt(n). Le test de Ljung-Box utilise Q(m)=n(n+2) somme_{k=1..m} rho(k)²/(n-k), comparé à une loi du chi-deux à m degrés de liberté (approximation, sans paramètres estimés). Les rendements logarithmiques sont log(P[t]/P[t-1]). Les proxys sont |r|, r² et la somme glissante de r² sur 20 observations. Le script appelle le module partagé et utilise un chargeur temporaire simple si celui-ci reste non implémenté.

La régression descriptive log(rho(k)) = a - beta log(k) conserve les retards positifs entre 1 et 60 par défaut ; elle fournit beta, R² et le nombre de points retenus. Les retards négatifs sont exclus, ce qui peut biaiser l'ajustement. Les tests comparent les calculs à statsmodels et vérifient les entrées invalides et les figures.

## 4. Résultats
Simulation GARCH(1,1), graine 162, 3000 rendements après 500 observations de chauffe ; coefficients omega=0,000002, alpha=0,12, beta=0,86. Aucun résultat Bloomberg n'est présenté.

| Variable | p-value Ljung-Box à 10 | Retards hors bande (sur 60) | Exposant descriptif | R² |
|---|---:|---:|---:|---:|
| r | 0,282 | 8 | -0,040 | 0,003 |
| abs_r | 1,76e-278 | 59 | 0,432 | 0,624 |
| r2 | 1,37e-267 | 58 | 0,469 | 0,523 |
| rv | sous précision numérique | 60 | 0,463 | 0,745 |

Les rendements ne rejettent pas le test à 10 et 20 retards, mais le rejettent à 60 (p=0,00491). Les proxys présentent une dépendance persistante, cohérente avec le regroupement de volatilité construit dans la simulation. Les fenêtres glissantes se chevauchent et induisent mécaniquement une autocorrélation. Les p-values nulles dans le CSV résultent de la précision numérique. Les figures `reports/figures/ilyasse_garch_simule_*.png` et `reports/ilyasse_acf_simulation.csv` documentent ces résultats. La suite locale complète a donné 234 tests réussis, dont 10 nouveaux, et 37 avertissements liés aux estimateurs existants.

## 5. Difficultés et limites
Les données Bloomberg sont absentes du ZIP ; le module partagé est encore un stub. La simulation ne valide pas les faits empiriques de Cont (2005). Un GARCH stationnaire peut produire une décroissance persistante sans mémoire longue véritable. Les bandes et le chi-deux sont des approximations sous hypothèses de bruit blanc ; l'hétéroscédasticité et les queues lourdes peuvent fausser l'inférence. Les tests multiples et la sélection des ACF positives imposent de la prudence. Une corrélation significative ne garantit pas une stratégie rentable après coûts.

## 6. Prochaines étapes
Intégrer le chargeur final, analyser des séries réelles identifiées, comparer les horizons et la sensibilité de la régression, relire les résultats avec l'équipe et ouvrir une PR après vérification des tests.

## 7. Total d'heures
Budget : 35 h. Total réellement effectué : à confirmer par Ilyasse, sans attribution automatique.
