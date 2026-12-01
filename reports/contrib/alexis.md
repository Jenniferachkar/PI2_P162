# Compte rendu individuel : Alexis Gardy

Période : du 07/11/2026 au 01/12/2026. Branche : `feat/alexis-simulation-montecarlo`.
Modules : `src/pi2/fbm/simulation.py`, `src/pi2/analysis/montecarlo.py`, `scripts/run_validation.py`, `tests/test_simulation.py`, `tests/test_montecarlo.py`.

## 1. Résumé

- Simulation **exacte** du fBm par Wood-Chan (plongement circulant + FFT, O(n log n)), avec contrôle des valeurs propres et erreur claire si la matrice circulante n'est pas positive.
- Fonction `monte_carlo` (contrat d'interface) : biais, écart-type, RMSE et écart-type asymptotique pour n'importe quel estimateur x -> H ou x -> (H, C).
- Variance asymptotique σ² des estimateurs 1 (a1) et 2 (a2) : on retrouve 0,68 / 0,56 / 0,50 de Coeurjolly pour a1 à H = 0,1 / 0,3 / 0,5, et le 0,79 de Coeurjolly à H = 0,7 s'explique par une somme coupée à |i| ≤ 50 (voir §3.3) ; σ² = 0,75 pour a2 à H = 0,5.
- Validation (N = 500, 2000, 5000 ; 200 répétitions ; 1 min 08 s) : les 4 estimateurs sont sans biais visible, et l'écart-type empirique des estimateurs 1 et 2 vaut 0,93 à 1,05 fois la valeur théorique (après une correction à N fini que j'ai ajoutée pour a2).
- Résultats relancés avec le module de Mathias une fois fusionné (relecture Jennifer, 01/12) : chiffres identiques pour les estimateurs 1, 2 et la régression MCO ; seule la version pondérée change un peu (poids diagonaux chez Mathias, covariance complète dans mon implémentation de secours).

## 2. Tableau des tâches

> Heures confirmées par Alexis le 01/12/2026. Les commits sont tous datés du 01/12/2026 (jour de la mise sur GitHub) : ils prouvent le contenu, pas la date du travail.

| Date | Tâche | Détail | Heures | Preuve (commit ou PR) |
|---|---|---|---|---|
| S1 (07-13/11) | Bibliographie et prise en main | Coeurjolly (2000) §3 (Wood-Chan) et §4.5.2 (variations discrètes), Wood et Chan (1994), contrat d'interface | 10 | — |
| S2 (14-20/11) | Simulation du fBm | `simulate_fbm` (Wood-Chan), contrôle des valeurs propres, tests de variance, d'autocorrélation et de reproductibilité | 10 | `6acf23a` |
| S3 (21-27/11) | Monte Carlo et variance asymptotique | `monte_carlo`, `simulate_estimates`, `summarize`, σ² pour a1/a2, troncature et correction de queue, tests | 8 | `b2c8896` |
| S4 (28/11-01/12) | Validation et compte rendu | `scripts/run_validation.py`, correction N fini, figures, CSV, ce compte rendu | 7 | `9641d97`, `f019c1a`, `02d7ec6`, PR (à ouvrir) |

## 3. Explication détaillée

### 3.1 Simulation du fBm (Wood-Chan)

On simule d'abord le bruit gaussien fractionnaire (fGn) de pas 1, G_k = B(k+1) − B(k), stationnaire, de covariance

γ(k) = ½ (|k+1|^(2H) − 2|k|^(2H) + |k−1|^(2H)).

Sa matrice de covariance (Toeplitz, taille n−1) est plongée dans une matrice **circulante** de taille 2m (m = plus petite puissance de 2 ≥ n−1), de première ligne (γ(0), …, γ(m), γ(m−1), …, γ(1)). Une circulante est diagonalisée par la transformée de Fourier : ses valeurs propres λ_k sont la FFT de la première ligne. Si toutes les λ_k sont ≥ 0, alors W = FFT(√(λ/2m) · Z), avec Z gaussien complexe standard, a une partie réelle de covariance exactement égale à la circulante ; ses n−1 premières composantes ont la covariance du fGn.

Par autosimilarité, les incréments sur la grille i/n valent C · n^(−H) · G_k ; on fait la somme cumulée et on ajoute B(0) = 0, ce qui donne E[(B(t) − B(s))²] = C² |t − s|^(2H).

Choix de conception :
- **exacte et rapide** : pas d'approximation (contrairement à Paxson ou à la méthode spectrale), coût O(n log n) au lieu de O(n³) pour Cholesky (la méthode de secours de Rayan) ;
- **valeurs propres** : pour le fGn le plongement minimal est toujours positif (Craigmile, 2003) ; je le vérifie quand même (tolérance relative 10⁻¹⁰ pour les arrondis). Si une valeur propre est négative, on double m (proposition de Wood et Chan), et après 8 doublements on lève une `ValueError` explicite ;
- **graine** : `np.random.default_rng(seed)`, donc trajectoire identique pour une même graine.

Vérifications (tests) : variance des incréments = C² n^(−2H) à 2 % près pour H ∈ {0,2 ; 0,5 ; 0,8} et C ∈ {1 ; 2,5} ; autocorrélations des incréments aux retards 1 à 3 égales à γ(k) à 0,02 près ; E[B(t)²] = t^(2H) ; cas H = 0,5 (incréments indépendants) ; valeurs propres ≥ 0 pour H de 0,05 à 0,95 et n jusqu'à 5000 ; reproductibilité ; paramètres invalides.

### 3.2 Monte Carlo

`monte_carlo(estimator_fn, H_list, N_list, n_rep, seed=0, asym_std_fn=None, C=1.0, simulator=simulate_fbm)` : pour chaque (H, N), n_rep trajectoires, puis moyenne, biais, écart-type (ddof = 1), RMSE et écart-type asymptotique. Les arguments après `seed` sont optionnels (le contrat est respecté).

- **Graines** : chaque (H, N) reçoit des graines dérivées de (seed, H, N) par `SeedSequence`. Résultat reproductible, indépendant de l'ordre des listes, et **tous les estimateurs voient les mêmes trajectoires** (comparaison plus précise).
- **Sortie** : `estimator_fn` peut renvoyer H ou (H, C) (on garde H). Une estimation qui échoue (ValueError) ou n'est pas finie est ignorée et comptée dans la colonne `n_ok`. Une `NotImplementedError` (stub d'un collègue) n'est pas cachée.
- Les estimations brutes (pour les histogrammes) sont données par `simulate_estimates`, et `summarize` fait le tableau. J'avais d'abord mis les estimations dans `df.attrs`, mais cela fait planter `pd.concat` : j'ai séparé les deux.

### 3.3 Variance asymptotique

Pour les estimateurs 1 et 2 : √N log N (Ĥ − H) → N(0, σ²), avec

σ² = ½ Σ_{i∈ℤ} ρ(i)², ρ(i) = π^a(i)/π^a(0), π^a(i) ∝ −½ Σ_{q,r} a_q a_r |q − r + i|^(2H).

Le facteur C² N^(−2H) se simplifie dans ρ.

**Choix de la troncature |i| ≤ 1000.** Pour un filtre d'ordre p (p = 1 pour a1, p = 2 pour a2), ρ(i) décroît comme |i|^(2H−2p), donc ρ(i)² comme |i|^(4H−4p). Le reste négligé vaut environ ρ(L)² L / (4p − 4H − 1) :
- a2 : décroissance en i^(4H−8), reste < 10⁻⁹ ; la troncature n'a aucun effet (identique à L = 100) ;
- a1, H ≤ 0,6 : reste < 10⁻³ ;
- a1, 1/2 < H < 3/4 : convergence très lente (reste en L^(4H−3)). Pour H = 0,7 : 0,808 (L = 100), 0,866 (L = 1000), 0,902 (L = 10⁴), 0,925 (L = 10⁵) ; avec la correction de queue on obtient 0,964 quel que soit L. J'ai ajouté l'option `correction_queue=True` ;
- a1, H ≥ 3/4 : la série **diverge** ; la vitesse √N log N n'est plus la bonne (comportement non gaussien connu pour a1) et la fonction renvoie +∞.

| H | σ² a1 (L = 1000) | σ² a1 (limite) | Coeurjolly a1 | σ² a2 |
|---|---|---|---|---|
| 0,1 | 0,682 | 0,682 | 0,68 | 0,928 |
| 0,3 | 0,563 | 0,563 | 0,56 | 0,839 |
| 0,5 | 0,500 | 0,500 | 0,50 | **0,750** |
| 0,7 | 0,866 | 0,964 | 0,79 | 0,668 |
| 0,8 | ∞ | ∞ | — | 0,630 |

Tableau complet (H de 0,05 à 0,95) : `reports/sigma2_asymptotique.csv`, figure `reports/figures/alexis_sigma2.png`. Pour a2, σ² décroît de 0,95 (H = 0,05) à 0,58 (H = 0,95) et reste fini pour tout H.

**Écart avec la valeur 0,79 à H = 0,7.** Avec la formule donnée, je trouve 0,866 (L = 1000) et 0,964 (limite), pas 0,79. Hypothèse de départ : 0,79 correspondrait à une somme tronquée plus tôt.

*Vérifié à la relecture (Jennifer) dans l'article :* la Table 1 de Coeurjolly (2000, p. 18) donne 0,6820765 / 0,5625909 / 0,5 / 0,7854074. En coupant la somme à |i| ≤ 50, on retrouve exactement ces quatre valeurs (aux 7 décimales). C'est d'ailleurs le choix fait dans son code R (`seuil <- 50`, p. 48). Donc le 0,79 n'est pas la vraie valeur limite : pour H ≤ 0,5 la troncature ne change rien, mais pour H = 0,7 la série converge si lentement que couper à 50 sous-estime σ². Nos valeurs (0,866 avec L = 1000, environ 0,96 à la limite) sont correctes. On peut le signaler au tuteur.

**Correction à N fini (pour a2).** L'estimateur résout log S_N = log c(H) − 2H log N avec c(H) = π^a_H(0). Par la méthode delta, la pente exacte en H est 2 log N − c′(H)/c(H), pas 2 log N. Pour a1, c = 1 et rien ne change. Pour a2, c(H) = 4 − 4^H : à N = 500 la correction réduit l'écart-type de 4 % (H = 0,1) à 26 % (H = 0,8). Elle disparaît quand N → ∞ mais très lentement (en 1/log N). Option `asym_std(..., correction_n_fini=True)`.

### 3.4 Estimateurs utilisés

Le script utilise `estimate_H_known_scale` et `estimate_H_C` du module de Mathias via le contrat (colonne `source` du CSV = « module de Mathias »). Avant la fusion de son module, il utilisait une implémentation de secours **dans le script** (pas dans son module), toujours présente :
- estimateurs 1 et 2 : H solution de S_N(a) = π^a_H(0) N^(−2H) (Brent sur ]0, 1[) ;
- estimateurs 3 (filtre a1) et 4 (filtre a2) : régression MCO de log S_N(a^m) sur log m, m = 1..5, pente = 2H ;
- version pondérée : moindres carrés généralisés avec la covariance asymptotique complète des log S_N(a^m), calculée au H de la MCO. Mathias a choisi des poids diagonaux (inverse de la variance de chaque point) ; c'est sa version qui sert maintenant.

La numérotation suit le contrat d'équipe : estimateur 3 = régression avec a1, estimateur 4 = régression avec a2, chacun en MCO ou pondéré (corrigé à la relecture : le script appelait « 3 » la MCO et « 4 » la version pondérée).

## 4. Résultats

Paramètres : H ∈ {0,1 ; 0,3 ; 0,5 ; 0,7 ; 0,8}, N ∈ {500 ; 2000 ; 5000}, 200 répétitions, graine 0, C = 1. Commande : `python scripts/run_validation.py` (environ 1 min 20 s). Tableau complet : `reports/validation_montecarlo.csv`.

**RMSE à N = 5000**

| Estimateur | H = 0,1 | 0,3 | 0,5 | 0,7 | 0,8 |
|---|---|---|---|---|---|
| 1 (a1, C connu) | 0,0013 | 0,0013 | 0,0012 | 0,0014 | 0,0032 |
| 2 (a2, C connu) | 0,0015 | 0,0015 | 0,0014 | 0,0012 | 0,0011 |
| 3 (a1, MCO) | 0,0077 | 0,0094 | 0,0102 | 0,0108 | 0,0152 |
| 3 (a1, pondéré) | 0,0076 | 0,0093 | 0,0099 | 0,0105 | 0,0147 |
| 4 (a2, MCO) | 0,0097 | 0,0122 | 0,0140 | 0,0144 | 0,0137 |
| 4 (a2, pondéré) | 0,0097 | 0,0121 | 0,0136 | 0,0142 | 0,0132 |

Avec la covariance complète (mon implémentation de secours), la version pondérée donnait 0,0111 pour a1 et 0,0122 pour a2 à H = 0,8.

**Écart-type empirique / écart-type asymptotique (estimateurs 1 et 2)**

| Estimateur | H | N = 500 | N = 2000 | N = 5000 |
|---|---|---|---|---|
| 1 (a1) | 0,1 | 0,94 | 0,99 | 0,97 |
| 1 (a1) | 0,3 | 0,99 | 0,96 | 1,02 |
| 1 (a1) | 0,5 | 0,99 | 1,05 | 1,04 |
| 1 (a1) | 0,7 | 0,86 | 1,00 | 0,93 |
| 2 (a2), sans / avec correction N fini | 0,1 | 0,89 / 0,93 | 0,91 / 0,95 | 0,93 / 0,96 |
| 2 (a2), sans / avec correction N fini | 0,5 | 0,83 / 0,93 | 0,92 / 1,01 | 0,97 / 1,05 |
| 2 (a2), sans / avec correction N fini | 0,8 | 0,76 / 1,02 | 0,78 / 1,00 | 0,83 / 1,05 |

Avec 200 répétitions, l'écart-type est lui-même estimé à environ ±5 % près : des rapports entre 0,93 et 1,05 sont compatibles avec 1.

Ce qu'on en retient :
- tous les biais sont inférieurs à 0,003 en valeur absolue à N ≥ 2000, sauf pour a1 à H = 0,8 avec l'estimateur 3 (entre −0,0033 et −0,0038) ;
- quand l'échelle est connue (1 et 2), l'erreur est environ 10 fois plus petite qu'en estimant aussi C (3 et 4), comme attendu : vitesse √N log N contre √N ;
- a1 se dégrade à H = 0,8 (RMSE × 2,5 pour l'estimateur 1) alors que a2 reste stable : cohérent avec σ² = ∞ pour a1 quand H ≥ 3/4. **Pour les données réelles, où H est inconnu, a2 est le choix sûr** ;
- la pondération diagonale n'améliore la MCO que de 1 à 3 % ; la covariance complète fait nettement mieux pour a1 à H élevé (0,0111 contre 0,0152 à H = 0,8) ;
- les histogrammes et QQ-plots de √N log N (Ĥ − H)/σ à N = 5000 sont proches de N(0, 1) pour tous les cas où σ² est fini.

Figures (`reports/figures/`) : `alexis_biais.png`, `alexis_rmse.png`, `alexis_std_vs_asymptotique.png`, `alexis_normalite_asymptotique.png`, `alexis_sigma2.png`.

Tests : `pytest` passe (142 tests, dont 42 dans `test_simulation.py` et 29 dans `test_montecarlo.py`). Après intégration de toutes les branches : 262 tests réussis.

## 5. Difficultés et limites

- Pour a1 à H = 0,7, la valeur limite de σ² (environ 0,96) n'est atteinte que très lentement : à N fini, l'écart-type « asymptotique » est donc moins fiable qu'aux petits H (le 0,79 de Coeurjolly vient d'une somme coupée à |i| ≤ 50, voir §3.3).
- a1 n'a pas de loi limite gaussienne pour H ≥ 3/4 : le tableau n'a pas d'écart-type asymptotique dans ce cas.
- L'écart-type asymptotique n'est calculé que pour les estimateurs 1 et 2 ; pour 3 et 4, la variance asymptotique (en 1/N) n'est pas encore codée.
- 200 répétitions donnent l'écart-type à environ ±5 % près : c'est suffisant pour valider, pas pour départager des estimateurs proches.
- Les estimateurs 1 et 2 supposent C = 1 sur [0, 1] : ils ne s'appliquent qu'à la simulation, pas aux données réelles.

## 6. Prochaines étapes

- Proposer à Mathias la pondération par covariance complète, qui fait mieux que les poids diagonaux pour a1 à H élevé.
- Présenter au tuteur l'explication du 0,79 (somme coupée à 50 dans l'article) et lui demander quelle valeur il préfère qu'on utilise.
- Coder la variance asymptotique des estimateurs 3 et 4, et passer à 1000 répétitions pour les figures finales.
- Figures finales et ma partie du compte rendu n°3 (planning S5-S6).

## 7. Total d'heures

**35 h** : S1 10 h, S2 10 h, S3 8 h, S4 7 h (budget de la grille : 35 h ; S3 a pris 2 h de moins et S4 2 h de plus que prévu).
