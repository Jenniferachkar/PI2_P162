# Compte rendu individuel de janvier : Mathias François

Phase multi-actifs. Branche : `feat/mathias-api`.
Fichiers : `src/pi2/estimators/api.py`, `src/pi2/estimators/confidence.py`, `src/pi2/estimators/sensitivity.py`, `scripts/run_estimators_multiasset.py`, `tests/test_api.py`.

**Toutes les valeurs ci-dessous viennent de données SIMULÉES** (fBm de H connu, ou prix simulés à partir d'un fGn). Il n'y avait pas de données Bloomberg dans `data/raw/` au moment de l'écriture. Les résultats sur les vrais actifs restent à produire (voir §6).

## 1. Résumé

- Une seule fonction `estimate_hurst(x, method, input="increments", **kw)` renvoie `dict(H, C, ci_low, ci_high, n)` pour les six méthodes : `cv1` à `cv4` (Coeurjolly) et `rs`, `gph` (fonctions de Rayan, importées avec repli).
- Convention trajectoire / incréments documentée et appliquée (§3.1). Sur du fGn de H ∈ {0,3 ; 0,5 ; 0,7} et N = 4096, les quatre estimateurs de Coeurjolly sont à moins de 0,025 de la vraie valeur (critère demandé : ±0,05). R/S et GPH ne respectent pas ±0,05 (§4.1).
- Intervalles à 95 % : bootstrap par blocs mobiles (B = 500, graine 0) pour toutes les méthodes, et intervalle asymptotique pour cv1/cv2, justifié par Coeurjolly (§3.2). Couverture mesurée : de 84 % à 98 % pour cv1 à cv4 (§4.2).
- Sensibilité à M : sur fBm exact, M de 2 à 10 déplace H d'au plus 0,05 ; M = 5 est conservé par défaut. La figure sur données de marché reste à faire (§4.3).
- Pipeline `run_estimators_multiasset.py` : 11 actifs × 3 séries × 6 méthodes (198 estimations) en environ 20 s en mode synthétique.

## 2. Tableau des tâches

Les dates sont celles de mes commits. **Les heures sont à compléter par moi : je ne les ai pas relevées.**

| Date | Tâche | Détail | Heures | Preuve |
|---|---|---|---|---|
| à compléter | API `estimate_hurst` | contrat, trajectoire/incréments, NaN, warnings | à compléter | commit de la branche `feat/mathias-api` |
| à compléter | Intervalles de confiance | bootstrap par blocs, asymptotique cv1/cv2 | à compléter | idem |
| à compléter | Sensibilité à M | `sensitivity_M`, figure | à compléter | idem |
| à compléter | Script multi-actifs | 3 séries × 6 méthodes, CSV, figure | à compléter | idem |
| à compléter | Tests | `tests/test_api.py` (81 tests) | à compléter | idem |
| à compléter | Compte rendu | ce fichier | à compléter | idem |
| | **Total** | budget : 10 h par semaine | **à compléter** | |

## 3. Explication détaillée

### 3.1 Convention trajectoire / incréments

Les estimateurs de Coeurjolly s'appliquent à une **trajectoire** de type fBm, x[i] = B(i/N). R/S et GPH s'appliquent aux **incréments**.

| `input` | Données typiques | cv1 à cv4 | rs, gph |
|---|---|---|---|
| `"increments"` (défaut) | rendement simple, log-rendement, variation de taux | somme cumulée des incréments centrés, 0 en tête | série telle quelle |
| `"path"` | log-volatilité, log-VIX | série telle quelle | `np.diff(x)` |

- **Centrage** (`center=True`) : une moyenne non nulle ajoute une tendance linéaire à la trajectoire. Le filtre a2 l'élimine, pas a1. Même correction que celle faite par Jennifer pour le script de comparaison (commit `4644b77`).
- **cv1 et cv2 supposent C = 1** (trajectoire normalisée B(i/N)). Sur des rendements de marché, S_N n'a pas cette échelle et H est faux : sur des bruits de variance 1 par pas, `cv1` donne H ≈ 0,00 au lieu de 0,5 (testé). L'API émet un `UserWarning` à chaque appel. **Pour les données de marché, utiliser cv3 et cv4**, qui ne dépendent que des rapports S_N(a^m) et sont insensibles à l'échelle (testé).
- **C** n'est estimé que par cv3 et cv4. Les autres méthodes renvoient NaN.
- **Données manquantes** : NaN retirés (avec warning) en mode incréments ; NaN de début et de fin retirés en mode trajectoire (cas d'une vol glissante) ; un NaN au milieu d'une trajectoire lève `ValueError`, car retirer un point crée un faux saut. Longueur minimale : 100.

### 3.2 Intervalles de confiance

**Bootstrap par blocs mobiles** (`confidence.py`) sur les incréments : blocs de taille √n (paramètre `block`), B = 500, graine fixe. On recalcule H sur chaque rééchantillon et on prend les quantiles à 2,5 % et 97,5 %. En mode trajectoire, on rééchantillonne `np.diff(x)` et on reconstruit la trajectoire à partir de x[0].

**Intervalle asymptotique pour cv1 et cv2.** Coeurjolly (2000, §4.5.2) : √N log N (Ĥ − H) → N(0, σ²), avec σ² = ½ Σ ρ(i)². Cela donne Ĥ ± 1,96 · σ / (√N log N · pente), avec la correction N fini pour a2 (dérivée de π(0)), que `asym_std` d'Alexis calcule déjà. Cet intervalle est justifié par le théorème, vérifié par simulation (§4.2), mais **il suppose C = 1** : pas de sens sur données de marché. Pour a1, valable seulement si H < 3/4.

**Limite du bootstrap par blocs.** Les blocs coupent la dépendance au-delà de leur longueur. Pour cv3/cv4, qui ne regardent que les échelles 1 à M, c'est sans importance. Pour R/S et GPH, qui mesurent justement la mémoire longue, l'intervalle est décalé vers 0,5 (§4.2 : couverture de R/S nulle à H = 0,3).

### 3.3 Choix de M

`sensitivity_M(x)` calcule cv3 et cv4 pour M = 2 à 10 ; `plot_sensitivity_M` trace H en fonction de M. Défaut dans le pipeline : M = 5 (valeur de ma première phase, conservée faute d'argument contraire).

## 4. Résultats (données simulées)

### 4.1 Justesse sur fGn, N = 4096, 10 trajectoires par H (écart max |Ĥ − H|)

| Méthode | H = 0,3 | H = 0,5 | H = 0,7 | biais moyen |
|---|---|---|---|---|
| cv1 | 0,002 | 0,003 | 0,004 | ≈ 0 |
| cv2 | 0,002 | 0,002 | 0,002 | ≈ 0 |
| cv3 | 0,018 | 0,024 | 0,024 | −0,002 à −0,004 |
| cv4 | 0,018 | 0,020 | 0,020 | −0,003 |
| rs | 0,106 | 0,078 | 0,048 | +0,089 ; +0,052 ; +0,012 |
| gph | 0,175 | 0,170 | 0,158 | +0,03 |

- cv1 à cv4 respectent ±0,05. R/S est biaisé vers le haut, surtout quand H est petit. GPH n'a presque pas de biais mais une forte variance (écart pouvant dépasser 0,15 sur une trajectoire). Ce sont les biais déjà décrits par Rayan dans `benchmarks.py`.
- La même fBm passée en trajectoire ou en incréments non centrés donne exactement le même H (testé pour les six méthodes). Avec le centrage par défaut, l'écart reste sous 0,01.

### 4.2 Couverture des IC à 95 %, N = 4096, 100 fBm par cas, B = 200

| Méthode | H = 0,3 | H = 0,5 | H = 0,7 | largeur moyenne (H = 0,5) |
|---|---|---|---|---|
| cv1 (asymptotique) | 0,91 | 0,97 | 0,98 | 0,005 |
| cv2 (asymptotique) | 0,90 | 0,90 | 0,90 | 0,006 |
| cv3 (bootstrap) | 0,92 | 0,90 | 0,84 | 0,040 |
| cv4 (bootstrap) | 0,93 | 0,92 | 0,94 | 0,056 |
| rs (bootstrap) | **0,00** | **0,27** | 0,93 | 0,078 |
| gph (bootstrap) | 0,97 | 1,00 | 0,95 | 0,344 |

- Pour cv1 à cv4, la couverture est proche de 95 % mais un peu en dessous pour cv3 à H = 0,7 (84 %). Le bootstrap par blocs sous-couvre légèrement ; l'asymptotique de cv1/cv2 est correcte à environ 5 points près.
- **R/S : les IC sont inutilisables**, car le biais de Ĥ n'est pas pris en compte (couverture 0 % à H = 0,3). GPH couvre bien, mais ses intervalles sont 6 à 9 fois plus larges que ceux de cv3 et cv4.
- Les tests automatiques vérifient des taux de couverture (≥ 75 % pour le bootstrap, ≥ 85 % pour l'asymptotique) plutôt qu'un seul tirage, car un IC à 95 % rate 1 fois sur 20.

### 4.3 Sensibilité à M (`reports/figures/mathias_sensitivity_M_synthetic.png`)

- Sur fBm exact (N = 2500), H varie d'au plus 0,045 quand M passe de 2 à 10 (de 0,27 à 0,31 pour H = 0,3 ; de 0,68 à 0,72 pour H = 0,7). Les écarts sont les plus grands pour M = 2 et 3, où la régression n'a que 2 ou 3 points.
- Sur |r| simulé à volatilité à mémoire longue, H monte régulièrement avec M (de 0,56 à 0,60) et cv3 reste environ 0,02 au-dessus de cv4.
- **Limite importante** : cette simulation ne reproduit pas l'écart observé sur les données gratuites Yahoo (S&P 500, |r| : 0,79 pour cv3 contre 0,57 pour cv4 à M = 5, puis 0,84 contre 0,84 à M = 20, voir `mathias.md`). Le choix de M ne peut donc être justifié que sur les données réelles : `python scripts/run_estimators_multiasset.py --sensitivity` trace la figure pour EURUSD, BTC et VIX dès que `data/raw/` est rempli.

### 4.4 Simple vs log

Sur des prix simulés dont les log-rendements sont un fGn (σ journalier de 0,4 % à 4 %, soit de type Treasuries à BTC), l'écart |H_simple − H_log| est **inférieur à 0,001 pour cv3 et cv4** et inférieur à 0,003 pour les autres méthodes, même à σ = 4 %. Sur ces données, le choix simple/log n'a donc aucun effet mesurable. L'hypothèse du prompt (écart plus fort pour BTC et les matières premières) n'est **pas vérifiée par cette simulation** : elle dépendrait de queues lourdes et de sauts que mon fGn gaussien n'a pas. À tester sur les vraies données.

### 4.5 Pipeline multi-actifs (mode `--synthetic`)

- `results/mathias_estimators_synthetic.csv` : 198 lignes, format « tidy » du contrat (asset, series, method, H, ci_low, ci_high, n, start, end) plus C, ci_method, status, note, H_true. Figure : `reports/figures/mathias_methods_by_asset_synthetic.png`.
- cv3 et cv4 retrouvent le H vrai des rendements simulés à moins de 0,045 (erreur moyenne −0,004). cv1 et cv2 s'en écartent fortement : c'est attendu, les prix simulés n'ont pas l'échelle C = 1 (marqueurs creux sur la figure).
- Une seule estimation échoue : cv2 sur la variation de taux simulée (aucune solution : S_N hors de la plage de l'équation). Elle est signalée dans la colonne `status`.

## 5. Limites

- **Aucune donnée réelle.** Tout vient de simulations gaussiennes, sans queues lourdes, sans sauts de roll des futures, sans volatilité variable.
- **Volatilité sur fenêtre glissante de 21 jours (repli du script).** Les fenêtres se chevauchent : les incréments de la log-vol sont filtrés par (1 − L²¹), ce qui fait descendre R/S et GPH (qui travaillent sur `np.diff`). Sur la vol simulée, GPH donne H de −0,2 à −0,5 : **H < 0 est un artefact, pas un résultat**. Les estimateurs cv3/cv4 sont moins touchés (H ≈ 0,5 sur des rendements i.i.d.). La vraie `build_vol_series` de Rayan doit être vérifiée de ce point de vue.
- **cv1 et cv2 ne sont pas valables sur données de marché** (C inconnu). Ils figurent dans le pipeline parce que le contrat d'équipe demande les six méthodes ; leurs lignes portent une `note`.
- **VIX simulé** : son log-niveau est une trajectoire de H connu, mais ses « rendements » n'ont pas de sens économique ici ; ne pas interpréter la ligne VIX des séries simple/log.
- **Repli pour les modules des autres** : `load_asset`, `build_return_series` (Jennifer) et `build_vol_series` (Rayan) ne sont pas encore sur `main`. Le script utilise leurs versions dès qu'elles existent et sinon des repères minimaux (`UST10_YLD` en points de base, `VIX` en log-niveau). Il faudra relancer sur le vrai code après fusion.
- Bootstrap par blocs : taille de bloc √n non optimisée.
- Poids de la régression pondérée : même ambiguïté que dans ma première phase (à confirmer avec le tuteur).

## 6. Prochaines étapes et questions pour le tuteur

- Relancer `scripts/run_estimators_multiasset.py` sur les exports Bloomberg (`data/raw/<asset_id>.csv`), puis `--sensitivity`, et confirmer ou changer M = 5.
- Après fusion des modules de Jennifer et de Rayan, relancer le pipeline sur le vrai code et vérifier le comportement de R/S et GPH sur la log-vol.
- **Questions pour le tuteur** :
  1. Pour la log-volatilité, faut-il estimer H sur la trajectoire de la log-vol (comme ici) ou sur ses incréments ? Et faut-il éviter les fenêtres glissantes qui se chevauchent ?
  2. Quel M retenir ? Un M petit voit les échelles 1 à 5 jours, un M grand mélange davantage de mémoire lente.
  3. Les IC bootstrap par blocs ne conviennent pas à R/S : faut-il un autre intervalle (par exemple un bootstrap paramétrique à partir d'un fGn ajusté) ?

## 7. Total d'heures

**À compléter** (budget : 10 h par semaine). Temps réel non relevé dans ce document.

## 8. Reproduire

```bash
python -m pytest tests/test_api.py -q                         # 81 tests
python scripts/run_estimators_multiasset.py --synthetic --sensitivity
python scripts/run_estimators_multiasset.py --assets EURUSD BTC   # quand data/raw/ est rempli
```

```python
from pi2.estimators.api import estimate_hurst
estimate_hurst(rendements, "cv3")                         # rendements : input="increments"
estimate_hurst(log_vol, "cv4", input="path")              # log-vol : trajectoire
```
