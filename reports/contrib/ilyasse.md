# Contribution individuelle — Ilyasse Dounia

## 1. Résumé
Le module calcule les autocorrélations et autocorrélations partielles.
Les bandes ponctuelles et le test de Ljung-Box complètent le diagnostic.
Le script analyse les rendements et trois proxys de volatilité.
Une simulation GARCH reproductible permet une première validation.
En attendant l'export Bloomberg, le script a été appliqué à cinq séries journalières gratuites (Yahoo Finance, 10 ans) : les proxys de volatilité sont fortement et durablement autocorrélés sur toutes les séries.

## 2. Tableau des tâches
Heures de la grille prévisionnelle de l'équipe, à confirmer par Ilyasse.

| Date (période prévue) | Tâche | Détail | Heures prévues | Preuve (commit ou PR) |
|---|---|---|---:|---|
| 07–20/11 | ACF/PACF | Calcul numérique | 7 | commit `194d80b`, PR #6 |
| 07–20/11 | Bandes et Ljung-Box | Inférence | 5 | commit `194d80b`, PR #6 |
| 14–27/11 | Application aux données | Script ; appliqué aux données gratuites Yahoo, Bloomberg en attente | 8 | commit `194d80b`, PR #6 |
| 21–27/11 | Figures | Interprétation | 5 | commit `194d80b`, PR #6 |
| 07–20/11 | Tests | Comparaison statsmodels | 3 | commit `194d80b`, PR #6 |
| 21/11–01/12 | Compte rendu | Méthodes et résultats | 5 | commit `194d80b`, PR #6 |
| 28/11–01/12 | Revue croisée | À confirmer | 2 | À compléter |

## 3. Explication détaillée
Pour une série centrée y, rho(k) = somme(y[t] y[t+k]) / somme(y[t]²). Le dénominateur commun correspond à l'estimateur non ajusté. La PACF utilise la récursion de Durbin-Levinson : le coefficient du dernier retard est obtenu en résolvant récursivement les équations de Yule-Walker. Les bandes ponctuelles sous bruit blanc sont ± z(1-alpha/2)/sqrt(n). Le test de Ljung-Box utilise Q(m)=n(n+2) somme_{k=1..m} rho(k)²/(n-k), comparé à une loi du chi-deux à m degrés de liberté (approximation, sans paramètres estimés). Les rendements logarithmiques sont log(P[t]/P[t-1]). Les proxys sont |r|, r² et la somme glissante de r² sur 20 observations. Le script utilise le chargeur commun `pi2.data.bloomberg` (`load_bloomberg_csv`, `compute_returns`, `volatility_proxies`) ; un chargeur simple de secours reste dans le script au cas où ce module ne serait pas disponible.

La régression descriptive log(rho(k)) = a - beta log(k) conserve les retards positifs entre 1 et 60 par défaut ; elle fournit beta, R² et le nombre de points retenus. Les retards négatifs sont exclus, ce qui peut biaiser l'ajustement. Les tests comparent les calculs à statsmodels et vérifient les entrées invalides et les figures.

## 4. Résultats
Simulation GARCH(1,1), graine 162, 3000 rendements après 500 observations de chauffe ; coefficients omega=0,000002, alpha=0,12, beta=0,86. 

| Variable | p-value Ljung-Box à 10 | Retards hors bande (sur 60) | Exposant descriptif | R² |
|---|---:|---:|---:|---:|
| r | 0,282 | 8 | -0,040 | 0,003 |
| abs_r | 1,76e-278 | 59 | 0,432 | 0,624 |
| r2 | 1,37e-267 | 58 | 0,469 | 0,523 |
| rv | sous précision numérique | 60 | 0,463 | 0,745 |

Les rendements ne rejettent pas le test à 10 et 20 retards, mais le rejettent à 60 (p=0,00491). Les proxys présentent une dépendance persistante, cohérente avec le regroupement de volatilité construit dans la simulation. Les fenêtres glissantes se chevauchent et induisent mécaniquement une autocorrélation. Les p-values nulles dans le CSV résultent de la précision numérique. Les figures `reports/figures/ilyasse_garch_simule_*.png` et `reports/ilyasse_acf_simulation.csv` documentent ces résultats. La suite locale complète a donné 234 tests réussis, dont 10 nouveaux, et 37 avertissements liés aux estimateurs existants (262 tests réussis après intégration de toutes les branches).

### Données journalières gratuites (en attendant Bloomberg)

**Attention : ce ne sont pas des données Bloomberg.** L'export n'étant pas encore fait, l'équipe a décidé d'utiliser en attendant des données gratuites Yahoo Finance (clôture ajustée, 01/12/2016 au 01/12/2026, environ 2 500 rendements par série, `scripts/download_free_data.py`). Commande : `python scripts/analyse_acf_bloomberg.py` ; résultats dans `reports/ilyasse_acf_resultats.csv` (la colonne `source` indique Yahoo). Les figures se régénèrent avec la même commande.

| Série | Variable | p-value Ljung-Box à 10 | p-value à 60 | Retards hors bande (sur 60) | Exposant descriptif | R² |
|---|---|---:|---:|---:|---:|---:|
| S&P 500 | r | 6e-46 | 4e-44 | 18 | 0,94 | 0,32 |
| S&P 500 | abs_r | < 1e-300 | < 1e-300 | 57 | 0,75 | 0,75 |
| S&P 500 | r2 | < 1e-300 | < 1e-300 | 26 | 1,37 | 0,75 |
| CAC 40 | r | 6e-06 | 7e-07 | 13 | 0,56 | 0,12 |
| CAC 40 | abs_r | 2e-309 | < 1e-300 | 58 | 0,51 | 0,74 |
| CAC 40 | r2 | 1e-237 | 2e-281 | 37 | 0,83 | 0,45 |
| Euro Stoxx 50 | r | 5e-06 | 4e-04 | 6 | 0,37 | 0,09 |
| Euro Stoxx 50 | abs_r | 3e-258 | < 1e-300 | 59 | 0,41 | 0,77 |
| Euro Stoxx 50 | r2 | 1e-197 | 5e-237 | 33 | 0,65 | 0,53 |
| Apple | r | 6e-10 | 3e-08 | 10 | 0,41 | 0,11 |
| Apple | abs_r | 1e-174 | 1e-276 | 42 | 0,81 | 0,62 |
| Apple | r2 | 1e-177 | 1e-187 | 25 | 1,24 | 0,61 |
| LVMH | r | 0,21 | 0,05 | 3 | −0,17 | 0,02 |
| LVMH | abs_r | 7e-47 | 5e-59 | 29 | 0,47 | 0,31 |
| LVMH | r2 | 5e-34 | 3e-24 | 12 | 0,71 | 0,32 |

La variance réalisée (rv) est hors bande sur 41 à 60 retards selon la série, mais ses fenêtres de 20 jours se chevauchent : cette autocorrélation est en partie mécanique et son test de Ljung-Box n'est pas interprétable.

Lecture :
- |r| est la variable la plus nette : 42 à 59 retards sur 60 hors bande (sauf LVMH, 29), décroissance lente bien ajustée par une loi puissance (R² de 0,62 à 0,77, hors LVMH). Avec ρ(k) ≈ k^(−β) et β = 2 − 2H, l'exposant 0,41 à 0,81 correspond à H entre 0,6 et 0,8, du même ordre que les estimateurs de Rayan et de Mathias sur |r| : c'est le regroupement de volatilité décrit par Cont (2005).
- r² est moins persistant que |r| (moins de retards hors bande), ce qui est attendu avec des queues épaisses : quelques très gros rendements (mars 2020) dominent r².
- Les rendements eux-mêmes rejettent aussi Ljung-Box sur les indices (surtout le S&P 500), contrairement à la simulation GARCH. Mais le test suppose des rendements i.i.d. : avec une volatilité qui varie (2020 en particulier), il rejette trop souvent. On ne peut donc pas conclure à une vraie autocorrélation des rendements ; il faudrait une version robuste à l'hétéroscédasticité.

## 5. Difficultés et limites
Les données Bloomberg ne sont pas encore exportées : les résultats sur données réelles utilisent des données gratuites Yahoo, à refaire sur Bloomberg. La simulation ne valide pas les faits empiriques de Cont (2005). Un GARCH stationnaire peut produire une décroissance persistante sans mémoire longue véritable. Les bandes et le chi-deux sont des approximations sous hypothèses de bruit blanc ; l'hétéroscédasticité et les queues lourdes peuvent fausser l'inférence. Les tests multiples et la sélection des ACF positives imposent de la prudence. Une corrélation significative ne garantit pas une stratégie rentable après coûts.

## 6. Prochaines étapes
Refaire l'analyse sur les exports Bloomberg et comparer avec les résultats Yahoo, comparer les horizons et la sensibilité de la régression, relire les résultats avec l'équipe et ouvrir une PR après vérification des tests.

## 7. Total d'heures
Budget : 35 h. Total réellement effectué : à confirmer par Ilyasse.
