# Compte rendu individuel : Rayan Garch

Période : du 7 novembre au 1er décembre 2026. Partie : estimateurs de comparaison.

> Les heures indiquées sont le budget prévu par la grille d'équipe, pas un relevé du temps passé.

## 1. Résumé

- Module `pi2.estimators.benchmarks` : R/S classique, R/S modifié de Lo, GPH et DFA, plus le test de Lo et l'écart-type de GPH.
- Script `scripts/compare_estimators.py` : biais et RMSE sur fBm simulé, puis H des rendements, |r| et r² avec un test de permutation.
- Sur simulation, parmi les 4 méthodes de comparaison, DFA a le plus petit RMSE sauf à H = 0,8 ; GPH est presque sans biais mais très dispersé ; R/S et Lo sont nettement biaisés.
- Données réelles : en attendant Bloomberg, appliqué à 5 séries journalières gratuites (Yahoo Finance, 10 ans). Rendements : H proche de 0,5 ; |r| et r² : H entre 0,62 et 0,94, significatif presque partout.
- Comparaison relancée après fusion de toutes les branches (relecture Jennifer, 01/12) : simulation Wood-Chan d'Alexis et estimateurs par variations discrètes de Mathias inclus. Sur simulation, les variations discrètes ont le plus petit RMSE ; sur |r|, l'estimateur 4 (a2) avec M = 5 donne H ≈ 0,55, bien en dessous des autres méthodes (voir §4).
- Non fait : ondelettes, données Bloomberg (prochaine réunion).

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
- Le script utilise `simulate_fbm` (Wood-Chan, Alexis), `monte_carlo` et les estimateurs par variations discrètes (Mathias) dès qu'ils existent ; sinon il simule un fBm exact par décomposition de Cholesky et saute les méthodes absentes.
- Sur les données, seuls les estimateurs par variations discrètes 3 et 4 sont utilisés : les 1 et 2 supposent C = 1. Ils s'appliquent à une trajectoire : on prend la somme cumulée des incréments **centrés**. Sans centrage, la moyenne de |r| ou r² crée une tendance linéaire que le filtre a1 n'élimine pas (H = 0,90 au lieu de 0,5 sur un bruit blanc |z|) ; corrigé à la relecture, avec un test.
- Comparer H à 0,5 ne suffit pas à cause des biais. Le script mélange la série (200 fois) : cela détruit la dépendance mais garde la loi des valeurs, queues lourdes comprises. On obtient l'intervalle à 95 % de H « sans mémoire » et une p-valeur unilatérale.

## 4. Résultats

fBm simulé (Wood-Chan, via `pi2.analysis.montecarlo`), 100 répétitions. Fichiers : `reports/comparaison_simulation.csv` et `reports/figures/rayan_comparaison_simulation.png`.

Biais / RMSE pour N = 2000 :

| Méthode | H = 0,2 | H = 0,5 | H = 0,8 |
|---|---|---|---|
| R/S | +0,118 / 0,119 | +0,054 / 0,061 | -0,026 / 0,043 |
| R/S Lo | +0,205 / 0,205 | +0,054 / 0,061 | -0,186 / 0,187 |
| GPH | +0,003 / 0,110 | -0,015 / 0,110 | -0,014 / 0,130 |
| DFA | +0,004 / 0,019 | -0,001 / 0,037 | -0,011 / 0,049 |
| Var. discrètes 1 (a1, C = 1) | +0,000 / 0,002 | -0,000 / 0,002 | +0,001 / 0,005 |
| Var. discrètes 2 (a2, C = 1) | +0,000 / 0,003 | -0,000 / 0,002 | +0,000 / 0,002 |
| Var. discrètes 3 (a1, régression) | -0,001 / 0,015 | -0,002 / 0,017 | -0,003 / 0,020 |
| Var. discrètes 4 (a2, régression) | -0,001 / 0,019 | -0,004 / 0,023 | -0,000 / 0,022 |

- Les variations discrètes font nettement mieux que toutes les autres méthodes (RMSE de 0,015 à 0,023 à C inconnu, 10 fois moins à C connu), ce qui est normal : elles sont construites pour le fBm.
- Parmi les autres, DFA a le plus petit RMSE, sauf à H = 0,8 (N = 500 et 2000), où le R/S classique fait mieux.
- GPH : biais inférieur à 0,02 partout, mais RMSE de 0,15 à 0,18 pour N = 500.
- R/S : surestime H = 0,2 et 0,5 (biais de petit échantillon).
- R/S Lo : avec le q automatique, H est ramené vers le centre (0,60 à 0,62 au lieu de 0,8). La correction absorbe une partie de la mémoire longue.

### Données journalières (gratuites, en attendant Bloomberg)

**Attention : ce ne sont pas des données Bloomberg.** On n'a pas encore pu faire l'export, donc on a décidé en équipe d'utiliser en attendant des données gratuites Yahoo Finance (prix de clôture ajusté, du 01/12/2016 au 01/12/2026, environ 2 500 jours par série, téléchargées avec `scripts/download_free_data.py`). Séries : S&P 500, CAC 40, Euro Stoxx 50, Apple, LVMH. On refera l'analyse sur Bloomberg pour la prochaine réunion.

Fichiers : `reports/comparaison_donnees.csv` et `reports/figures/rayan_comparaison_donnees.png`. Test de permutation avec 200 mélanges ; « significatif » = p-valeur < 0,05 (H plus grand que sans dépendance).

| Méthode | H sur r | H sur \|r\| | H sur r² |
|---|---|---|---|
| R/S | 0,55 à 0,56 | 0,71 à 0,83 | 0,67 à 0,78 |
| R/S Lo | 0,55 à 0,57 | 0,66 à 0,69 | 0,62 à 0,66 |
| GPH | 0,26 à 0,62 | 0,78 à 0,91 | 0,62 à 0,73 |
| DFA | 0,45 à 0,49 | 0,73 à 0,94 | 0,70 à 0,84 |
| **Significatif (4 méthodes ci-dessus)** | **0 cas sur 20** | **20 cas sur 20** | **18 cas sur 20** |
| Var. discrètes 3 (a1, M = 5) | 0,45 à 0,52 | 0,62 à 0,79 | 0,59 à 0,81 |
| Var. discrètes 4 (a2, M = 5) | 0,43 à 0,50 | 0,52 à 0,57 | 0,43 à 0,72 |
| **Significatif (var. discrètes)** | **0 cas sur 10** | **7 cas sur 10** | **7 cas sur 10** |

L'estimateur 4 (a2) n'est significatif que pour 2 séries sur 5 sur |r| et r². Avec M = 5, la régression ne regarde que les échelles de 1 à 5 jours, et le filtre a2 retire un niveau qui varie lentement : il ne voit donc presque pas la persistance de la volatilité. Vérification rapide sur |r| : avec M = 20, a1 et a2 donnent le même H (0,84 et 0,84 sur le S&P 500, 0,80 et 0,76 sur le CAC 40). Le choix de M est à discuter avec le tuteur.

Test de Lo sur toute la série (seuil 5 %) : rejet de l'absence de mémoire longue pour |r| sur les 5 séries, pour r² sur 4 séries (pas le S&P 500), et jamais pour les rendements.

**Question clé :**
- Rendements : oui, H est proche de 0,5. Les écarts (R/S un peu au-dessus de 0,5, DFA un peu en dessous) restent dans l'intervalle « sans dépendance » : ils viennent du biais des méthodes, pas des données. GPH varie beaucoup (0,26 à 0,62) car il est très dispersé ; la valeur de 0,26 sur le S&P 500 est juste sous l'intervalle (0,27 à 0,71) mais aucune autre méthode ne la confirme.
- |r| et r² : oui, H est nettement au-dessus de 0,5 pour toutes les méthodes, et presque toujours significatif. C'est ce que dit Cont : pas de mémoire dans les signes des rendements, mais une dépendance forte et persistante dans la volatilité (regroupement de volatilité).
- Ça ne suffit pas pour parler de vraie mémoire LONGUE : le test de permutation détecte aussi une dépendance courte mais très persistante (voir les limites).

## 5. Difficultés et limites

- Données réelles : seulement des données gratuites Yahoo pour l'instant, pas Bloomberg. Les résultats peuvent un peu changer avec Bloomberg (prix non ajustés, autres séries).
- Sur cette série synthétique (volatilité AR(1) de coefficient 0,98, donc à mémoire courte mais très persistante), |r| et r² donnent un H de 0,76 à 1,04 et le test de Lo rejette. Un H élevé sur données journalières ne prouve donc pas à lui seul une mémoire longue.
- Le test de permutation détecte toute dépendance, courte ou longue : il ne les distingue pas.
- Queues lourdes : l'estimation sur r² est la plus fragile (moments d'ordre élevé).
- Non-stationnarité : un changement de niveau de volatilité (crise) ressemble à de la mémoire longue.
- Données journalières seulement : rien à dire sur les échelles intrajournalières avant LOBSTER.
- Choix de réglages (tailles de blocs, power de GPH, q) : leur sensibilité n'a pas été étudiée.

## 6. Prochaines étapes

1. Refaire l'analyse sur les exports Bloomberg (prochaine réunion) et comparer avec les résultats Yahoo.
2. Étudier la sensibilité à `power` (GPH), à q (Lo) et aux tailles de blocs.
3. Étudier l'influence de M (nombre de dilatations) pour les variations discrètes sur |r| et r².
4. Ajouter l'estimateur par ondelettes d'Abry-Veitch (bibliothèque `pywt`).
5. Faire la revue de code croisée.

## 7. Total d'heures

35 h budgétées dans la grille. Temps réel non relevé dans ce document.
