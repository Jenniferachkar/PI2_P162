# Compte rendu individuel : Rayan Garch

Période : du 7 novembre au 1er décembre 2026. Partie : estimateurs de comparaison.

> Les heures indiquées sont le budget prévu par la grille d'équipe, pas un relevé du temps passé.

## 1. Résumé

- Module `pi2.estimators.benchmarks` : R/S classique, R/S modifié de Lo, GPH et DFA, plus le test de Lo et l'écart-type de GPH.
- Script `scripts/compare_estimators.py` : biais et RMSE sur fBm simulé, puis H des rendements, |r| et r² avec un test de permutation.
- Sur simulation, DFA a le plus petit RMSE sauf à H = 0,8 ; GPH est presque sans biais mais très dispersé ; R/S et Lo sont nettement biaisés.
- Non fait : application aux séries Bloomberg, comparaison avec les variations discrètes (pas encore disponibles), ondelettes.
- La simulation utilisée est une solution de secours (Cholesky), à relancer avec le module Wood-Chan.

## 2. Tableau des tâches

| Date | Tâche | Détail | Heures | Preuve (commit ou PR) |
|---|---|---|---|---|
| 01/12/2026 | R/S classique et R/S modifié de Lo | `hurst_rs`, `lo_statistic` | 8 (budget) | PR « [Rayan] benchmarks » |
| 01/12/2026 | Périodogramme (GPH) | `hurst_gph`, `gph_regression` | 7 (budget) | PR « [Rayan] benchmarks » |
| 01/12/2026 | DFA ou ondelettes | `hurst_dfa` (ondelettes non faites) | 5 (budget) | PR « [Rayan] benchmarks » |
| 01/12/2026 | Comparaison des estimateurs | script, tableau CSV, figure (simulation seulement) | 6 (budget) | PR « [Rayan] benchmarks » |
| 01/12/2026 | Tests unitaires | `tests/test_benchmarks.py` | 3 (budget) | PR « [Rayan] benchmarks » |
| 01/12/2026 | Rédaction de la partie du compte rendu | `reports/contrib/rayan.md` | 4 (budget) | PR « [Rayan] benchmarks » |
| À venir | Revue de code croisée | pas encore faite | 2 (budget) | aucune à ce jour |
| | **Total budgété** | | **35** | |

La date est celle de livraison des fichiers.

## 3. Explication détaillée

Les quatre estimateurs prennent en entrée les **incréments** x (les rendements). H = 0,5 : pas de mémoire ; H > 0,5 : persistance ; H < 0,5 : anti-persistance.

### 3.1 R/S (Mandelbrot)

Pour un bloc de taille n : Z_k = somme des (x_i - moyenne) jusqu'à k, R = max Z - min Z, S = écart-type du bloc. La moyenne de R/S sur les blocs disjoints croît comme n^H. H est la pente de log(R/S) sur log n, pour une vingtaine de tailles réparties logarithmiquement entre 10 et N/4. Les blocs constants (prix figés) sont écartés. N doit valoir au moins 100.

### 3.2 R/S modifié de Lo (1991)

S² est remplacé par la variance de long terme de Newey-West : S²(q) = gamma_0 + 2 Σ_{j=1..q} (1 - j/(q+1)) gamma_j. Les poids de Bartlett garantissent une variance positive ou nulle. Avec q = 0 on retrouve le R/S classique (vérifié par un test).

Choix de q par défaut : règle d'Andrews utilisée par Lo, q = partie entière de (3n/2)^(1/3) (2|ρ|/(1-ρ²))^(2/3), où ρ est l'autocorrélation d'ordre 1, avec q ≤ n/4.

Deux usages à distinguer :
- `hurst_rs(modified=True)` applique ce dénominateur à chaque taille de bloc, pour obtenir un H. C'est une adaptation : Lo ne propose pas cet estimateur.
- `lo_statistic` calcule le test d'origine sur toute la série : V = R / (S(q) √N). Au seuil de 5 %, on rejette l'absence de mémoire longue si V sort de [0,809 ; 1,862].

### 3.3 GPH (Geweke et Porter-Hudak, 1983)

Périodogramme I(λ) aux m = N^0,5 premières fréquences de Fourier λ_j = 2πj/N. Près de zéro, log I(λ_j) = c - d log(4 sin²(λ_j/2)) + erreur. On estime d par moindres carrés, puis H = d + 1/2. Écart-type asymptotique de d : π / √(6 Σ (X_j - X̄)²), avec X_j le régresseur.

### 3.4 DFA d'ordre 1 (Peng et al., 1994)

Profil Y = somme cumulée des incréments centrés. Pour chaque taille s (10 à N/4), on découpe Y en boîtes depuis le début et depuis la fin, on retire la droite des moindres carrés dans chaque boîte, et F(s) est la racine de la moyenne des résidus au carré. H est la pente de log F(s) sur log s.

### 3.5 Comparaison et significativité

- Simulation : H dans {0,2 ; 0,5 ; 0,8}, N dans {500 ; 2000}, 100 répétitions, graine 2026. Toutes les méthodes voient les mêmes trajectoires. N est le nombre de points de la trajectoire, donc N - 1 incréments.
- Tant que `simulate_fbm` n'est pas disponible, le script simule un fBm exact par décomposition de Cholesky. `monte_carlo` et les estimateurs par variations discrètes sont branchés automatiquement dès qu'ils existent.
- Sur les données, seuls les estimateurs par variations discrètes 3 et 4 sont prévus : les 1 et 2 supposent C = 1.
- Comparer H à 0,5 ne suffit pas à cause des biais. Le script mélange la série (200 fois) : cela détruit la dépendance mais garde la loi des valeurs, queues lourdes comprises. On obtient l'intervalle à 95 % de H « sans mémoire » et une p-valeur unilatérale.

## 4. Résultats

fBm simulé (Cholesky), 100 répétitions. Fichiers : `reports/comparaison_simulation.csv` et `reports/figures/rayan_comparaison_simulation.png`.

Biais / RMSE pour N = 2000 :

| Méthode | H = 0,2 | H = 0,5 | H = 0,8 |
|---|---|---|---|
| R/S | +0,119 / 0,120 | +0,057 / 0,063 | -0,023 / 0,040 |
| R/S Lo | +0,207 / 0,208 | +0,058 / 0,064 | -0,183 / 0,185 |
| GPH | -0,019 / 0,111 | -0,002 / 0,109 | +0,011 / 0,120 |
| DFA | +0,009 / 0,019 | +0,001 / 0,036 | -0,008 / 0,051 |

- DFA a le plus petit RMSE, sauf à H = 0,8 (N = 500 et 2000), où le R/S classique fait mieux.
- GPH : biais inférieur à 0,02 partout, mais RMSE de 0,16 à 0,18 pour N = 500.
- R/S : surestime H = 0,2 et 0,5 (biais de petit échantillon).
- R/S Lo : avec le q automatique, H est ramené vers le centre (0,60 à 0,62 au lieu de 0,8). La correction absorbe une partie de la mémoire longue.

**Question clé (H des rendements, de |r| et de r²) : pas encore de réponse.** Aucune série Bloomberg n'était disponible. Aucune conclusion sur la mémoire longue de la volatilité ne peut être tirée à ce stade.

## 5. Difficultés et limites

- Données réelles : la partie Bloomberg a seulement été testée sur une série synthétique au format d'export, avec le chargeur de la branche `feat/jennifer-data`.
- Sur cette série synthétique (volatilité AR(1) de coefficient 0,98, donc à mémoire courte mais très persistante), |r| et r² donnent un H de 0,76 à 1,04 et le test de Lo rejette. Un H élevé sur données journalières ne prouve donc pas à lui seul une mémoire longue.
- Le test de permutation détecte toute dépendance, courte ou longue : il ne les distingue pas.
- Queues lourdes : l'estimation sur r² est la plus fragile (moments d'ordre élevé).
- Non-stationnarité : un changement de niveau de volatilité (crise) ressemble à de la mémoire longue.
- Données journalières seulement : rien à dire sur les échelles intrajournalières avant LOBSTER.
- Choix de réglages (tailles de blocs, power de GPH, q) : leur sensibilité n'a pas été étudiée.

## 6. Prochaines étapes

1. Relancer la comparaison une fois la simulation, le Monte Carlo et les variations discrètes fusionnés.
2. Exécuter le script sur les exports Bloomberg et répondre à la question clé.
3. Étudier la sensibilité à `power` (GPH), à q (Lo) et aux tailles de blocs.
4. Ajouter l'estimateur par ondelettes d'Abry-Veitch (bibliothèque `pywt`).
5. Faire la revue de code croisée.

## 7. Total d'heures

35 h budgétées dans la grille. Temps réel non relevé dans ce document.
