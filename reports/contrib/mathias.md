# Compte rendu individuel : Mathias François

Période : du 07/11/2026 au 01/12/2026. Branche : `feat/mathias-estimators`.
Modules : `src/pi2/estimators/discrete_variations.py`, `tests/test_discrete_variations.py`.

## 1. Résumé

- Les quatre estimateurs par variations discrètes (Coeurjolly, §4.5.2, k = 2) sont codés pour les filtres a1 et a2 : H avec C = 1 connu (1 et 2), puis (H, C) par régression sur les dilatations (3 et 4).
- Version pondérée de la régression, avec des poids égaux à l'inverse de la variance asymptotique de chaque point.
- Validation sur fBm simulé (Wood-Chan d'Alexis, 200 répétitions) : à N = 5000, RMSE de H de 0,001 à 0,003 quand C est connu et de 0,008 à 0,015 quand C est inconnu.
- Pour les estimateurs 1, 2 et la régression non pondérée, on retrouve les résultats de l'implémentation de secours d'Alexis.
- Pas encore appliqué aux données Bloomberg.

## 2. Tableau des tâches

| Date | Tâche | Détail | Heures | Preuve (commit ou PR) |
|---|---|---|---|---|
| 01/12/2026 | Spécification des formules | S_N, π(0), dilatation | 4 (budget) | `9a5f6ae`, PR « [Mathias] estimateurs » |
| 01/12/2026 | Filtres, S_N, π(0) | `s_n`, `pi0` | 6 (budget) | `9a5f6ae`, PR « [Mathias] estimateurs » |
| 01/12/2026 | Estimateurs 1 et 2 | `estimate_H_known_scale` | 6 (budget) | `9a5f6ae`, PR « [Mathias] estimateurs » |
| 01/12/2026 | Estimateurs 3 et 4 | `estimate_H_C`, version pondérée | 8 (budget) | `9a5f6ae`, PR « [Mathias] estimateurs » |
| 01/12/2026 | Tests unitaires et docstrings | `tests/test_discrete_variations.py` | 4 (budget) | `bdcd240`, PR « [Mathias] estimateurs » |
| 01/12/2026 | Rédaction de la partie du compte rendu | `reports/contrib/mathias.md` | 4 (budget) | `bfb90aa`, PR « [Mathias] estimateurs » |
| À venir | Revue de code croisée | pas encore faite | 3 (budget) | aucune à ce jour |
| | **Total budgété** | | **35** | |

La date est celle de livraison des fichiers.

## 3. Explication détaillée

### 3.1 Modèle et notations

On observe x[i] = B(i/N), i = 0..N−1, où B est un fBm : E[(B(t) − B(s))²] = C² |t − s|^(2H). H règle la régularité (H = 0,5 : brownien ; H > 0,5 : incréments positivement corrélés ; H < 0,5 : négativement corrélés), C l'échelle.

Un filtre a = (a_0, …, a_l) donne la série V(i/N) = Σ_q a_q x[i − q], i = l..N−1. Les filtres utilisés sont a1 = (−1, 1) (différence première, ordre 1) et a2 = (−1, 2, −1) (différence seconde, ordre 2). Leurs coefficients sont de somme nulle : une constante ajoutée à x disparaît (a2 élimine aussi une tendance linéaire).

V est centrée, stationnaire, de variance C² π(0) avec

π(0) = −½ N^(−2H) Σ_{q,r} a_q a_r |q − r|^(2H),

soit **N^(−2H)** pour a1 et **N^(−2H) (4 − 2^(2H))** pour a2. `pi0` calcule la formule générale ; les tests vérifient les deux formes fermées.

La statistique de base est la variance empirique S_N(a) = moyenne des V². Le filtre dilaté a^m place a_j en position j·m (zéros ailleurs), ce qui revient à regarder la trajectoire à l'échelle m. Sa variance est C² m^(2H) π(0).

### 3.2 Estimateurs 1 et 2 (C = 1 connu)

On égale la variance empirique à la variance théorique.

- **Estimateur 1 (a1)** : S_N = N^(−2H), donc H = −log S_N / (2 log N).
- **Estimateur 2 (a2)** : N^(−2H) (4 − 2^(2H)) = S_N, sans solution explicite. Le membre de gauche décroît de 3 (H → 0) à 0 (H → 1) : il y a au plus une solution, trouvée par la méthode de Brent (`scipy.optimize.brentq`). S'il n'y a pas de changement de signe (S_N ≥ 3 par exemple), la fonction renvoie NaN avec un avertissement, plutôt qu'une valeur au bord qui passerait pour une estimation.

Ces deux estimateurs utilisent le niveau de S_N : si C ≠ 1, ils sont faux. Ils ne servent donc que sur la simulation.

### 3.3 Estimateurs 3 et 4 (C inconnu)

En prenant le logarithme, pour m = 1..M (M = 5 par défaut) :

log S_N(a^m) ≈ 2H log m + θ, avec θ = log(C² N^(−2H) π̃(H)),

où π̃ = 1 pour a1 et 4 − 2^(2H) pour a2. D'où :

- H = pente / 2 ;
- C = N^H exp(θ/2) / √π̃(H).

L'estimateur 3 correspond à a1, l'estimateur 4 à a2. H ne dépend que des rapports entre les S_N(a^m) : il est insensible à l'échelle des données (vérifié par un test), donc applicable aux données de marché. Si H sort de ]0, 1[, π̃ peut ne plus être défini : C vaut alors NaN avec un avertissement.

### 3.4 Version pondérée

Les points de la régression n'ont pas la même précision. La variance asymptotique de log S_N(a^m) est proportionnelle à 2 Σ_i ρ_m(i)² / N, avec ρ_m la corrélation de la série filtrée par a^m. Elle augmente avec m (les valeurs filtrées se recouvrent davantage). En moindres carrés pondérés, le poids est **l'inverse** de cette variance.

La consigne d'équipe écrit « poids = 2 Σ ρ² ». J'ai interprété cette quantité comme la variance et pris son inverse. La comparaison numérique (§4) va dans ce sens : la lecture littérale fait moins bien que la régression non pondérée. **À confirmer avec le tuteur.**

ρ_m dépend de H : on prend le H de la régression non pondérée, borné à [0,01 ; 0,99]. La somme est tronquée à |i| ≤ 1000. Pour a1 et H ≥ 3/4 la série diverge ; les poids dépendent alors de la troncature, mais l'estimateur reste calculable.

Les covariances entre points sont ignorées (poids diagonaux).

### 3.5 Précautions numériques

- a1 n'a de limite gaussienne que pour H < 3/4 : avertissement si H estimé > 0,7. a2 est valable sur ]0, 1[.
- `ValueError` si la série est constante, contient NaN ou inf, n'est pas 1D, est trop courte, ou si S_N est nul aux arrondis près (droite filtrée par a2). Le Monte Carlo d'Alexis compte ces cas comme des échecs.
- Le filtrage est fait par `np.convolve(..., mode="valid")`, qui calcule exactement Σ_q a_q x[i − q].

## 4. Résultats

fBm simulé avec C = 1, H ∈ {0,1 ; 0,3 ; 0,5 ; 0,7 ; 0,8}, 200 répétitions, graine 0 (`monte_carlo` / `simulate_estimates`), M = 5.

**RMSE de H à N = 5000**

| Estimateur | H = 0,1 | 0,3 | 0,5 | 0,7 | 0,8 |
|---|---|---|---|---|---|
| 1 (a1, C connu) | 0,0013 | 0,0013 | 0,0012 | 0,0014 | 0,0032 |
| 2 (a2, C connu) | 0,0015 | 0,0015 | 0,0014 | 0,0012 | 0,0011 |
| 3 (a1, non pondéré) | 0,0077 | 0,0094 | 0,0102 | 0,0108 | 0,0151 |
| 3 (a1, pondéré) | 0,0076 | 0,0093 | 0,0099 | 0,0105 | 0,0147 |
| 4 (a2, non pondéré) | 0,0097 | 0,0122 | 0,0140 | 0,0145 | 0,0137 |
| 4 (a2, pondéré) | 0,0097 | 0,0121 | 0,0136 | 0,0142 | 0,0132 |

**Choix des poids : RMSE de H à N = 500**

| Variante | H = 0,1 | 0,3 | 0,5 | 0,7 | 0,8 |
|---|---|---|---|---|---|
| a1 non pondéré | 0,0230 | 0,0301 | 0,0292 | 0,0309 | 0,0351 |
| a1 poids = 1 / (2 Σρ²) (retenu) | 0,0227 | 0,0297 | 0,0284 | 0,0295 | 0,0339 |
| a1 poids = 2 Σρ² (lecture littérale) | 0,0232 | 0,0308 | 0,0304 | 0,0327 | 0,0367 |
| a1 covariance complète (secours d'Alexis) | 0,0227 | 0,0288 | 0,0282 | 0,0261 | 0,0283 |

**RMSE de C (vraie valeur 1), régression pondérée**

| Filtre | N | H = 0,1 | 0,3 | 0,5 | 0,7 | 0,8 |
|---|---|---|---|---|---|---|
| a1 | 500 | 0,13 | 0,18 | 0,19 | 0,22 | 0,30 |
| a1 | 5000 | 0,06 | 0,08 | 0,09 | 0,10 | 0,15 |
| a2 | 500 | 0,17 | 0,25 | 0,28 | 0,33 | 0,36 |
| a2 | 5000 | 0,08 | 0,10 | 0,13 | 0,14 | 0,14 |

Ce qu'on en retient :

- à N = 5000, tous les biais sur H sont inférieurs à 0,004 en valeur absolue ;
- connaître C réduit l'erreur sur H d'un facteur 4 à 13 ;
- C est beaucoup moins précis que H, car l'erreur sur H est amplifiée par le facteur N^H ;
- la pondération diagonale n'apporte qu'un gain faible ; la covariance complète fait nettement mieux pour a1 à H élevé (0,0110 contre 0,0147 à H = 0,8, N = 5000) ;
- a1 se dégrade à H = 0,8, a2 reste stable : a2 est préférable quand H est inconnu.

Exemple pour reproduire une ligne :

```python
from pi2.analysis.montecarlo import monte_carlo
from pi2.estimators.discrete_variations import estimate_H_C

monte_carlo(lambda x: estimate_H_C(x, "a1", weighted=True), [0.1, 0.3, 0.5, 0.7, 0.8], [5000], 200)
```

Tests : `pytest` passe (224 tests sur l'ensemble du dépôt).

## 5. Difficultés et limites

- Ambiguïté sur la définition des poids (§3.4).
- Poids diagonaux : les S_N(a^m) sont corrélés entre eux, ce n'est pas la pondération optimale.
- M = 5 fixé, sans étude de sensibilité.
- Validation sur fBm exact uniquement. Les données de marché (queues lourdes, volatilité variable) ne vérifient pas ces hypothèses.
- Les estimateurs 1 et 2 ne s'appliquent pas aux données réelles (C inconnu).

## 6. Prochaines étapes

- Appliquer les estimateurs 3 et 4 aux séries Bloomberg journalières (via `scripts/compare_estimators.py`).
- Faire relancer `scripts/run_validation.py` par Alexis avec ce module (ses chiffres actuels viennent de l'implémentation de secours).
- Étudier l'influence de M et tester la pondération par covariance complète.

## 7. Total d'heures

35 h budgétées dans la grille. Temps réel non relevé dans ce document.
