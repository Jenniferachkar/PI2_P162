# Compte rendu individuel : Rayan Garch, phase multi-actifs (janvier 2027)

Partie : séries de volatilité et volatilité rugueuse. Branche `feat/rayan-volatility`.

> **Statut des chiffres.** Les résultats du §3 viennent de données **synthétiques** (validation des méthodes). Les résultats sur les vrais actifs (§4) sont à remplir après l'export Bloomberg, en copiant le tableau que `python scripts/run_volatility.py` affiche à la fin.

## 1. Ce que j'ai fait

| Fichier | Contenu |
|---|---|
| `src/pi2/data/volatility.py` | `build_vol_series(df, method, window=21, log=True)` du contrat : `rv`, `abs`, `parkinson`, `gk`, + `sauts_suspects` (sauts de roll) |
| `src/pi2/analysis/rough_vol.py` | méthode des moments m(q, Δ) pour q ∈ {0,5 ; 1 ; 1,5 ; 2 ; 3}, H, C et IC, figure de linéarité, `hurst_log_vol` (moments + R/S + GPH) |
| `src/pi2/estimators/benchmarks.py` | `resultat_rs` et `resultat_gph` : R/S et GPH au format `dict(H, C, ci_low, ci_high, n)`, à brancher par Mathias dans `estimate_hurst` (`"rs"`, `"gph"`) |
| `scripts/run_volatility.py` | boucle sur les 11 actifs, 4 proxys × 4 fenêtres (1, 5, 21, 63 j), 3 estimateurs ; VIX à part ; mode `--demo` sans Bloomberg |
| `tests/test_volatility.py` | 34 tests sur données synthétiques (vol constante, fBm de H connu, OHLC factices, script complet) |

Choix de construction :

- **Échelle commune.** Toutes les vols sont à l'échelle d'un jour : `rv` = racine de (Σ r² / w), c'est-à-dire la variance réalisée de `volatility_proxies` (Jennifer) divisée par w. Un test vérifie l'égalité exacte avec sa fonction. Le log ne diffère que d'une constante, donc H est inchangé. Annualisation en option (252 jours, 365 pour BTC).
- **Cas particuliers du contexte commun.** UST10_YLD : variations de taux (`returns_kind="diff"`) et range en niveau. VIX : son log-niveau est directement la série de vol. Futures génériques : les rendements à plus de 10 écarts-types robustes sont signalés (dates affichées) et retirés de `rv`/`abs` ; Parkinson et GK ne sont pas touchés, car le range d'un jour de roll vient d'un seul contrat. CL1 : la clôture négative du 20/04/2020 est retirée avec un warning (log impossible).
- **OHLC manquants.** Erreur explicite par défaut ; `fallback=True` replie sur `rv` avec un warning. Le script saute la méthode et l'affiche.
- **Replis.** `load_asset` (Jennifer) et `estimate_hurst` (Mathias) ne sont pas encore sur `main`. J'utilise un `try/except ImportError` dans mes fichiers, avec un chargeur OHLC local qui réutilise les fonctions de lecture de `bloomberg.py`, et mes adaptateurs R/S/GPH. Dès que leurs fonctions arrivent, elles sont prises automatiquement.

## 2. Méthode des moments (rough volatility)

Si log σ_t se comporte comme un fBm de paramètre H : m(q, Δ) = moyenne |log σ_{t+Δ} − log σ_t|^q ≈ K_q Δ^{qH}. Pour chaque q, la pente ζ_q de log m sur log Δ vaut q·H. On prend H comme la pente de ζ_q sur q (droite passant par l'origine), et C tel que m(2, Δ) ≈ C² Δ^{2H} (Δ en jours). L'IC à 95 % est approché par 5 sous-échantillons contigus. La figure `rayan_moments_<actif>.png` montre les deux vérifications : droites en log-log (R² affichés) et alignement de ζ_q sur q·H. Si ζ_q n'est pas linéaire en q, c'est un signe de multifractalité.

Retards : de Δ = w à max(50, 4w) jours, répartis en échelle log. En dessous de w, une vol calculée sur une fenêtre glissante est lissée, ce qui tire la pente vers 1.

## 3. Résultats chiffrés (validation sur données synthétiques)

**Tests.** fBm de H = 0,1 et 0,3 pris comme log-vol : H retrouvé à ± 0,05 (moyenne sur 10 graines à H = 0,1 : 0,099). R² des droites > 0,95, et ζ_q = q·H à ± 0,03. Vol constante connue (σ = 1 %/jour) : `rv`, `abs`, Parkinson et GK retrouvent σ à 3 à 6 % près.

**Biais des proxys.** Modèle à vol rugueuse simulé (H = 0,1, prix brownien intrajournalier de 50 pas, OHLC journaliers, 2 500 jours, 10 graines). Le tableau donne le H obtenu par les moments, moyenne ± écart-type, selon le proxy :

| Proxy de vol | ν = 0,3 | ν = 0,6 |
|---|---|---|
| log σ latent (vrai, inobservable) | 0,097 ± 0,008 | 0,097 ± 0,008 |
| GK journalier (w = 1) | 0,043 ± 0,006 | 0,074 ± 0,007 |
| Parkinson journalier (w = 1) | 0,039 ± 0,004 | 0,071 ± 0,007 |
| \|r\| journalier | 0,005 ± 0,001 | 0,017 ± 0,003 |
| rv, w = 5 | 0,049 ± 0,011 | 0,099 ± 0,015 |
| rv, w = 21 | 0,154 ± 0,062 | 0,227 ± 0,062 |
| GK, w = 21 | 0,260 ± 0,055 | 0,277 ± 0,058 |
| rv, w = 63 | 0,257 ± 0,132 | 0,288 ± 0,114 |
| GPH sur GK journalier | 0,098 | 0,113 |
| R/S sur GK journalier | 0,194 | 0,219 |

(ν = vol de la vol. Calculs : `simuler_ohlc` du script, puis `estimate_h_moments`.)

Ce qu'on en retient :

1. **Deux biais opposés.** Le bruit de mesure d'un proxy journalier tire H vers 0 ; |r| est le pire cas (H ≈ 0 même si la vraie vol est rugueuse). Le lissage d'une fenêtre glissante tire H vers le haut. Un H faible n'est donc une preuve de rugosité que s'il est **stable entre les proxys**.
2. Le biais dû au bruit diminue quand la vol varie davantage (ν = 0,6) : il dépend du rapport entre signal et bruit, donc de l'actif.
3. GPH sur le range journalier est presque sans biais ici : il ne regarde que les basses fréquences, peu touchées par un bruit blanc. R/S surestime nettement H (biais connu pour H < 0,5, cf. `rayan.md`).
4. Conclusion pratique : sur les vrais actifs, je présenterai côte à côte GK journalier (moments), rv 21 j (moments) et GPH sur GK journalier. Les deux premiers encadrent la vraie valeur.

## 4. Résultats sur les actifs (à remplir après l'export Bloomberg)

Commande : `python scripts/run_volatility.py`, puis coller ici le tableau affiché.

| actif | moments gk 1j | moments parkinson 1j | moments rv 21j | GPH | remarque |
|---|---|---|---|---|---|
| … | | | | | |

**Interprétation à rédiger avec les vrais chiffres.** Les questions posées :

- **La vol est-elle rugueuse (H < 0,5) sur tous les actifs ?** Sur les indices actions, Gatheral, Jaisson et Rosenbaum (2018) trouvent H de l'ordre de 0,1, à partir de variances réalisées intraday. Avec des données journalières, le critère est la cohérence : H < 0,5 à la fois avec GK journalier et avec rv 21 j (qui surestime), et ζ_q linéaire en q.
- **Lesquels diffèrent ?** Points à regarder :
  - **VIX** : vol implicite 30 jours, donc une moyenne anticipée sur un mois. On s'attend à ce qu'elle soit plus lisse que la vol réalisée. À comparer à la rv 21 j du S&P (`rayan_vix_vs_spx.png`, si un fichier SPX est dans `data/raw`).
  - **BTC** : cotation 7j/7, donc un « jour » n'a pas la même durée, et une vol de vol élevée (un biais dû au bruit plus faible d'après le §3).
  - **Matières premières** : sauts de roll (nombre affiché par le script, colonne `n_sauts`), saisonnalité (gaz naturel, maïs) et épisode CL1 d'avril 2020.
  - **UST10_YLD** : variations de taux ; sans PX_HIGH/PX_LOW, seuls `rv` et `abs` sont disponibles.

## 5. Figures produites

- `reports/figures/rayan_logvol_<ACTIF>.png` : log-vol par méthode (fenêtre 21 j).
- `reports/figures/rayan_moments_<ACTIF>.png` : droites des moments et linéarité en q (GK journalier si OHLC, sinon rv 21 j).
- `reports/figures/rayan_h_par_methode.png` : carte de H (moments) par actif × proxy × fenêtre.
- `reports/figures/rayan_vix_vs_spx.png` : VIX et vol réalisée du S&P.
- Mode `--demo` : les mêmes figures préfixées `rayan_demo_`, dans un dossier temporaire (non versionnées).

## 6. Limites

- Pas de données intraday : les proxys journaliers sont bruités (biais vers le bas) ou lissés (biais vers le haut), cf. §3.
- IC des moments par sous-échantillons : approché, et un peu large (blocs plus courts).
- Parkinson et GK supposent un prix sans dérive et continu dans la journée. Ils ignorent le saut d'ouverture (overnight) des actifs non cotés en continu.
- Seuil de 10 écarts-types robustes pour les rolls : règle simple, dates à contrôler à la main. Le vrai traitement (raccord des contrats) dépend de `load_asset`.
- BTC et VIX : les retards sont comptés en jours de cotation, pas en temps calendaire.

## 7. Questions pour le tuteur

1. Pour la vol, préférez-vous qu'on demande un export intraday Bloomberg (barres 5 min) pour construire une vraie variance réalisée, ou les proxys journaliers (GK) suffisent-ils pour le rendu ?
2. Faut-il corriger le bruit de mesure (par exemple en ajustant m(2, Δ) = a + b Δ^{2H}, avec a = variance du bruit) ?
3. Pour les futures, voulez-vous des séries raccordées (back-adjusted) plutôt que le retrait des jours de roll ?
4. Pour le VIX, faut-il estimer H sur le VIX lui-même ou sur la « vol de la vol » (rv de log VIX) ?

## 8. Heures par semaine

> Budget : 10 h par semaine. Semaine du 14 au 20/12 : estimation a posteriori (pas de relevé au jour le jour). Semaine du 21 au 27/12 : prévisionnel, à corriger avec le réel avant la fusion de la PR.

| Semaine | Tâches | Heures | Statut |
|---|---|---|---|
| 14-20/12/2026 | Lecture du contexte commun et du dépôt (1 h) ; `build_vol_series` et cas particuliers (3 h) ; méthode des moments et figure (3 h) ; adaptateurs R/S et GPH (1 h) ; `run_volatility.py` et mode démo (2 h) ; tests (1,5 h) ; compte rendu (0,5 h) | 12 | estimé |
| 21-27/12/2026 | Lancement sur l'export Bloomberg et contrôle des rolls (3 h) ; interprétation et §4 (2 h) ; branchement sur `load_asset` / `estimate_hurst` (2 h) ; corrections après relecture de la PR (2 h) ; relecture de la PR d'un collègue (1 h) ; préparation de la réunion de janvier (2 h) | 12 | prévu |
| 28/12/2026-04/01/2027 | | à compléter | |
| **Total** | | **12 estimées + 12 prévues** | |
