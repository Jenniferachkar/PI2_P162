# Compte rendu individuel de janvier : Alexis Gardy

Phase multi-actifs. Branche : `feat/alexis-montecarlo2`.
Fichiers : `src/pi2/analysis/montecarlo_calibrated.py`, `src/pi2/analysis/rolling_hurst.py`, `scripts/run_montecarlo_calibrated.py`, `tests/test_montecarlo_calibrated.py`.

> **Origine des données.** Les §2 et §3 viennent de fBm simulés. Le §4 utilise des données **gratuites Yahoo Finance** (27/12/2016 au 24/12/2026 environ), en attendant l'export Bloomberg. L'or spot (XAU) n'existe pas sur Yahoo : le future GC1 le remplace.

## 1. Résumé

- **Quel estimateur croire ?** À la taille de nos séries (2 500 à 3 650 rendements), **cv4 est le seul fiable pour tout H** : RMSE ≤ 0,02, IC corrects. cv3 est un peu plus précis, mais ses IC sont trop étroits à H = 0,1 et 0,7. R/S est biaisé vers le haut et GPH trop dispersé.
- **Simple ou log ?** Aucune différence visible aux volatilités de nos actifs (0,5 % à 4 % par jour) avec cv3, cv4 et R/S. Il faudrait une volatilité supérieure à 16 % par jour. Seul GPH bouge un peu.
- **H est-il stable ?** Pour les rendements, on ne détecte **aucun changement de H significatif** sur les 10 actifs, malgré des bosses visibles en 2020 (EURUSD, or). Pour la volatilité, la série rv 21 jours ne permet pas de répondre avec cv3 et cv4 (§4.3).
- **À discuter en équipe :** la règle qui retire les « sauts de roll » supprime de vraies journées de crise sur le pétrole (§4.4).

## 2. Fiabilité des estimateurs (Monte Carlo calibré)

500 fBm par cas, H ∈ {0,1 ; 0,3 ; 0,5 ; 0,7}, IC à 95 % de `estimate_hurst` (bootstrap B = 200 pour cv3, cv4, R/S et GPH ; asymptotique pour cv1 et cv2). N est le nombre de rendements : 2 600 pour EURUSD, 3 650 pour BTC, 2 500 pour les autres (N réel arrondi à 50 près).

Chaque case donne le **pire des quatre H** : RMSE / couverture de l'IC. En pratique H est inconnu, il faut donc que la méthode marche partout.

| Méthode | N = 1000 | N = 2500 | N = 3650 (BTC) | N = 5000 | Verdict |
|---|---|---|---|---|---|
| cv1 | 0,004 / 94 % | 0,002 / 93 % | 0,002 / 93 % | 0,002 / 94 % | fBm simulé seulement (C = 1) |
| cv2 | 0,004 / 94 % | 0,002 / 94 % | 0,002 / 94 % | 0,002 / 94 % | fBm simulé seulement (C = 1) |
| cv3 | 0,026 / 72 % | 0,015 / 68 % | 0,013 / 66 % | 0,011 / 65 % | H fiable, IC trop étroit |
| **cv4** | 0,031 / 91 % | 0,020 / 89 % | 0,016 / 89 % | 0,014 / 87 % | **fiable** |
| R/S | 0,155 / 0 % | 0,139 / 0 % | 0,133 / 0 % | 0,127 / 0 % | non fiable |
| GPH | 0,139 / 21 % | 0,110 / 0 % | 0,097 / 0 % | 0,091 / 0 % | non fiable |

Critères (choisis par moi) : « fiable » si |biais| ≤ 0,02, RMSE ≤ 0,05 et couverture ≥ 85 %. L'incertitude sur une couverture est d'environ ± 2 points.

Détail à N = 2500 :

| Méthode | Biais (H = 0,1 / 0,3 / 0,5 / 0,7) | Couverture (H = 0,1 / 0,3 / 0,5 / 0,7) |
|---|---|---|
| cv3 | 0,000 / 0,000 / 0,000 / −0,005 | 68 / 93 / 95 / 86 % |
| cv4 | 0,001 / 0,000 / 0,000 / −0,001 | 89 / 95 / 95 / 97 % |
| R/S | +0,138 / +0,094 / +0,052 / +0,011 | 0 / 0 / 38 / 97 % |
| GPH | +0,014 / −0,007 / +0,003 / +0,006 | 0 / 100 / 100 / 97 % |

- **Rendements (H proche de 0,5)** : cv3 et cv4 conviennent tous les deux, IC compris.
- **H faible (vol rugueuse, H ≈ 0,1)** : préférer cv4. L'IC de cv3 rate la vraie valeur une fois sur trois.
- **R/S** : son biais baisse très lentement avec N (+0,154 à N = 1000, +0,127 à N = 5000, pour H = 0,1). Un R/S de 0,55 sur des rendements est ce qu'on attend quand H vaut 0,5.
- **GPH** : presque sans biais, mais un écart-type de 0,1 par série. Il ne distingue que de gros écarts.
- L'IC bootstrap de GPH a une couverture nulle à H = 0,1 car les blocs coupent la dépendance et ramènent H vers 0,5. C'est la limite déjà signalée par Mathias.

Figure : `reports/figures/alexis_rmse_vs_N.png`. Tableaux : `results/alexis_mc_calibrated.csv`, `results/alexis_fiabilite.csv` (verdict par actif).

## 3. Rendement simple ou log (prix simulés)

Prix P = P0·exp(σ·B_H), N = 2500, 200 trajectoires. Écart absolu moyen |H simple − H log|, pire des H ∈ {0,3 ; 0,5 ; 0,7} :

| Méthode | σ = 0,5 % (EURUSD) | 1 % | 2 % | 4 % (BTC) | 8 % | 16 % | 32 % |
|---|---|---|---|---|---|---|---|
| cv3 | 0,0001 | 0,0001 | 0,0003 | 0,0006 | 0,0014 | 0,0045 | **0,0165** |
| cv4 | 0,0001 | 0,0002 | 0,0004 | 0,0008 | 0,0017 | 0,0041 | **0,0140** |
| R/S | 0,0002 | 0,0004 | 0,0009 | 0,0017 | 0,0035 | 0,0078 | **0,0221** |
| GPH | 0,0022 | 0,0044 | 0,0085 | **0,0158** | **0,0294** | **0,0568** | **0,1006** |

En gras : écart supérieur à 0,01, le seuil que j'appelle « visible ».

- **Pourquoi c'est si petit :** e^x − 1 ≈ x + x²/2. Pour x = 4 %, le terme en plus vaut 0,08 %, soit 2 % du rendement.
- **GPH** dépasse 0,01 vers σ = 2 à 4 %, mais seulement à H = 0,3. Cela reste 6 fois plus petit que son propre bruit.
- **Sur les vraies séries entières** (cv4), l'écart est ≤ 0,003 pour 9 actifs sur 10, et de 0,007 pour le VIX (σ = 8 % par jour). Sur fenêtres de 500 jours, il monte jusqu'à 0,023 (VIX) et 0,010 (BTC). Les queues lourdes l'amplifient donc un peu.

**Conclusion : le choix simple ou log ne change pas les conclusions sur H.** On peut garder les log-rendements, sauf quand un prix est négatif (CL1 le 20/04/2020, jour retiré).

Figure : `reports/figures/alexis_simple_vs_log_sim.png`. Tableau : `results/alexis_simple_vs_log.csv`.

## 4. H est-il stable dans le temps ? (données Yahoo)

Fenêtres de 500 jours de cotation, pas de 20 jours, cv3 et cv4 avec IC. Un point de la courbe décrit les 500 jours **qui précèdent** : la crise de 2020 reste dans les fenêtres jusqu'en 2022.

### 4.1 Méthode du test

H(t) bouge toujours un peu, même si le vrai H est constant (écart-type d'environ 0,04 à 0,05 pour cv4 sur 500 jours). Je compare donc sa dispersion à celle de 500 séries où le **signe** de chaque rendement est tiré au sort. Elles gardent les mêmes queues lourdes et les mêmes périodes agitées, mais H y vaut 0,5 partout.

### 4.2 Log-rendements (cv4)

| Actif | H (série entière) | IC 95 % | H min – max | Dispersion | Dispersion si H constant | p |
|---|---|---|---|---|---|---|
| EURUSD | 0,506 | 0,47 – 0,56 | 0,42 – 0,64 | 0,061 | 0,042 | 0,08 |
| GC1 (or) | 0,498 | 0,44 – 0,55 | 0,40 – 0,63 | 0,062 | 0,043 | 0,09 |
| UST10_FUT | 0,477 | 0,44 – 0,51 | 0,41 – 0,52 | 0,023 | 0,048 | 0,98 |
| UST10_YLD | 0,486 | 0,45 – 0,52 | 0,42 – 0,55 | 0,023 | 0,049 | 0,97 |
| BTC | 0,481 | 0,45 – 0,51 | 0,40 – 0,55 | 0,034 | 0,053 | 0,96 |
| VIX | **0,446** | 0,41 – 0,47 | 0,39 – 0,53 | 0,034 | 0,055 | 0,92 |
| CL1 (WTI) | 0,472 | 0,43 – 0,51 | 0,36 – 0,59 | 0,066 | 0,049 | 0,14 |
| NG1 (gaz) | 0,457 | 0,41 – 0,51 | 0,37 – 0,52 | 0,034 | 0,051 | 0,84 |
| HG1 (cuivre) | 0,472 | 0,42 – 0,52 | 0,41 – 0,56 | 0,034 | 0,043 | 0,76 |
| C1 (maïs) | 0,517 | 0,47 – 0,57 | 0,45 – 0,59 | 0,035 | 0,043 | 0,71 |

- **Aucun p sous 5 %**, et cv3 confirme (p ≥ 0,32 partout). On ne peut pas rejeter « H constant », pour aucun actif.
- **Covid 2020** : pour les fenêtres qui contiennent toute la période, cv4 monte en moyenne à 0,62 sur EURUSD (0,49 avant) et à 0,59 sur l'or (0,47 avant), puis revient quand mars 2020 sort de la fenêtre. L'effet vient surtout de quelques journées extrêmes : cv3 monte moins (0,55 et 0,50). C'est compatible avec le hasard selon le test.
- **2022** : CL1 passe d'environ 0,41 à 0,55 avec cv4, mais cv3 ne bouge pas (0,48 à 0,50). Pas de conclusion possible.
- **VIX** : seul actif dont l'IC exclut 0,5 avec cv3 et cv4. H < 0,5 traduit un retour vers la moyenne, attendu pour une volatilité.
- UST10_FUT et UST10_YLD excluent aussi 0,5 avec cv3 seulement (0,470 et 0,476) : écart faible, à confirmer sur Bloomberg.

### 4.3 Volatilité

**La vol réalisée sur 21 jours ne convient pas à cv3 et cv4.** D'un jour à l'autre, un seul r² entre dans la fenêtre et un seul en sort. Aux échelles de 1 à 5 jours, la série ressemble donc à une marche aléatoire, avec H ≈ 0,5, quel que soit l'actif. Vérification : en mélangeant les jours au hasard (plus aucune mémoire), cv4 donne entre 0,46 et 0,54. Neuf actifs ont cette série (le VIX utilise son log-niveau) : sept sont dans cette bande. Seuls BTC (0,546) et HG1 (0,562) en sortent, de peu. Un « H = 0,5 stable » sur cette série décrit la fenêtre glissante, pas le marché.

J'ai donc ajouté la série |rendement| (`abs_r`), traitée comme des incréments. H sur la série entière :

| Méthode | H sur \|r\|, 10 actifs | Si aucune mémoire (jours mélangés) |
|---|---|---|
| GPH (basses fréquences) | 0,86 à 1,02 ; VIX 0,67 | 0,28 à 0,71 |
| cv3 | 0,59 à 0,68 | 0,47 à 0,53 |
| cv4 | 0,47 à 0,55 ; VIX 0,62 | 0,46 à 0,54 |

- **La mémoire longue de la volatilité est bien là** : GPH dépasse la bande pour 9 actifs sur 10, et cv3 pour les 10.
- **cv4 ne la voit presque pas** : le filtre a2 regarde les variations les plus rapides, où le bruit de |r| domine. L'estimateur le plus fiable sur un fBm n'est donc pas le meilleur sur |r|, qui n'est pas un fBm.
- **Stabilité** : cv4 sur |r| varie beaucoup pour BTC (0,40 à 0,71), mais je n'ai pas de test valable pour cette série. Je ne conclus pas.

### 4.4 Sauts des futures

J'applique la règle de l'équipe (retrait au-delà de 10 écarts-types robustes). Jours retirés : CL1 9, C1 3, NG1 2, GC1 1, HG1 1.

- **CL1 : les 9 jours sont tous entre le 09/03 et le 30/04/2020.** La plupart sont de vrais mouvements du Covid, pas des rolls. Avec ou sans eux, H (cv4) vaut **0,408 ou 0,472**.
- **C1 : les 3 jours sont à la mi-juillet** (2021, 2022, 2023), au moment de l'échéance du contrat de juillet. Là, la règle semble bien détecter des rolls (H = 0,495 ou 0,517).
- Pour les autres, l'effet sur H est inférieur à 0,01.
- La conclusion du §4.2 ne change pas si on garde les sauts (CL1 : p = 0,17 au lieu de 0,14).

Figures : `reports/figures/alexis_rolling_<actif>.png` (10 actifs). Tableaux : `results/alexis_rolling.csv`, `results/alexis_stabilite.csv`.

## 5. Limites

- Données Yahoo, pas Bloomberg : à relancer sur `data/raw/<actif>.csv`. XAU manque.
- Le Monte Carlo suppose un fBm gaussien. Avec des queues lourdes et une vol variable, les vraies erreurs sont probablement plus grandes que celles du §2.
- **« Pas de changement détecté » ne veut pas dire « H constant ».** Avec des fenêtres de 500 jours, le test ne voit que de grands changements (il détecte un passage de 0,3 à 0,7 dans les tests ; je n'ai pas mesuré sa puissance pour un écart plus petit).
- Une fenêtre isolée peut s'écarter de plus de 0,1 par hasard : sur fBm, 2,5 % des fenêtres de 500 points avec cv4 à H = 0,7. Le test automatique vérifie donc que 95 % des fenêtres de 1000 points restent à ± 0,1, pas toutes.
- Futures Yahoo non ajustés au roll : seuls les très gros sauts sont repérés.
- `load_asset` (Jennifer) n'est pas encore sur `main` ; le script le prendra dès qu'il existe.

## 6. Questions pour le tuteur

1. Pour la volatilité, sur quelle série estimer H : log-vol journalière (Garman-Klass, Rayan), |r|, ou vol réalisée intraday ? La rv 21 jours ne donne pas d'information aux petites échelles.
2. Pour les futures, faut-il utiliser des contrats ajustés au roll (option Bloomberg) plutôt que retirer les grands mouvements ?
3. Une fenêtre de 500 jours convient-elle, ou préférez-vous 1000 jours (deux fois moins de fenêtres indépendantes, mais une erreur plus faible) ?

## 7. Heures par semaine

**À compléter par moi** (budget : 10 h par semaine).

| Semaine | Tâches | Heures |
|---|---|---|
| 2-8/12/2026 | à compléter | à compléter |
| 9-15/12/2026 | à compléter | à compléter |
| 16-22/12/2026 | à compléter | à compléter |
| 23/12/2026-04/01/2027 | à compléter | à compléter |
| | **Total** | **à compléter** |

## 8. Reproduire

```bash
python -m pytest tests/test_montecarlo_calibrated.py -q       # 17 tests
python scripts/run_montecarlo_calibrated.py --yahoo           # données gratuites dans data/raw/
python scripts/run_montecarlo_calibrated.py                   # tout (Monte Carlo : 14 min sur 6 coeurs)
python scripts/run_montecarlo_calibrated.py --fast            # 50 trajectoires, sorties temporaires
```
