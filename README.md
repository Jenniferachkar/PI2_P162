# PI² P162 : Analyse de l'autocorrélation sur données de carnet d'ordres (LOBSTER)

Projet PI² n°162, ESILV, équipe **P162_T1** : Jennifer El Achkar, Mathias François, Alexis Gardy, Ilyasse Dounia, Rayan Garch.
Tuteur : Jiang Pu. Partenaire : Thomas Verrier.

> **Dépôt privé : les données Bloomberg ne doivent jamais être poussées** (conditions d'utilisation).

## But du projet (phase actuelle)

On code des estimateurs du paramètre de Hurst H du mouvement brownien fractionnaire (fBm) :

1. la méthode centrale, les variations discrètes de Coeurjolly (2000, §4.5.2), avec k = 2 et les filtres a1 = (-1, 1) et a2 = (-1, 2, -1) ;
2. des estimateurs de comparaison (R/S, R/S modifié de Lo, GPH, DFA).

On les valide d'abord sur du fBm simulé (H connu), puis on les applique aux données journalières Bloomberg (prix, rendements, |r|, r², variance réalisée), en attendant les données LOBSTER. Tant que l'export Bloomberg n'est pas fait, on utilise des données gratuites Yahoo Finance au même format (`python scripts/download_free_data.py`).
En parallèle, on étudie l'ACF/PACF des séries, en lien avec l'article de Cont (2005).

## Installation

```bash
git clone <URL_DU_REPO>
cd PI2_P162
python -m venv .venv
# Windows : .venv\Scripts\activate    |    Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Lancer les tests

```bash
pytest            # tous les tests
pytest tests/test_bloomberg.py -v   # un seul module
```

`tests/test_structure.py` vérifie que les noms et arguments des fonctions respectent le contrat d'interface. S'il casse, c'est que quelqu'un a renommé une fonction.

## Données Bloomberg

1. Exporter depuis le terminal de la salle des Terrasses : PX_LAST, journalier, 10 ans minimum, quelques indices et actions.
2. Mettre les fichiers (CSV ou xlsx, colonnes `Date` et `PX_LAST`) dans `data/raw/`. Ce dossier est ignoré par git. Un fichier = un titre.
3. Lancer `python scripts/prepare_data.py` : les séries propres (prix, rendements, proxys de volatilité) sont écrites dans `data/processed/`.

## Qui possède quel module

| Module | Fichier | Responsable |
|---|---|---|
| Squelette, données Bloomberg, coordination | `src/pi2/data/bloomberg.py`, `scripts/prepare_data.py` | Jennifer |
| Variations discrètes (estimateurs 1 à 4) | `src/pi2/estimators/discrete_variations.py` | Mathias |
| Simulation fBm (Wood-Chan) + Monte Carlo | `src/pi2/fbm/simulation.py`, `src/pi2/analysis/montecarlo.py` | Alexis |
| ACF / PACF / Ljung-Box | `src/pi2/analysis/acf.py` | Ilyasse |
| R/S, Lo, GPH, DFA + comparaison | `src/pi2/estimators/benchmarks.py` | Rayan |

Chacun écrit aussi ses tests (`tests/test_<module>.py`) et son compte rendu individuel (`reports/contrib/<prenom>.md`).

## Arborescence

```
src/pi2/            code du package (un sous-dossier par partie)
tests/              tests pytest
scripts/            scripts à lancer (préparation des données, validation, comparaison)
data/raw/           exports Bloomberg (NON versionnés)
data/processed/     séries nettoyées (NON versionnées)
reports/contrib/    comptes rendus individuels
reports/figures/    figures produites par les scripts
```

## Règles Git (à respecter par tout le monde)

1. `git pull origin main` puis `git checkout -b feat/<prenom>-<module>`.
2. Faire des petits commits souvent, en français : `feat(module): ce que ça fait`. Les commits servent aussi de preuve de nos heures.
3. Avant chaque push : `pytest` doit passer. Puis `git pull --rebase origin main` et `git push origin <ma-branche>`.
4. Ouvrir une Pull Request vers `main` (titre `[Prénom] module`, description : ce qui a été fait + heures). On ne pousse **jamais** directement sur `main`.
5. Code propre : docstrings en français, annotations de types, pas de chemin absolu, graine aléatoire fixée, pas de données ni de secrets dans git.
6. Ne modifier que ses propres fichiers. Si la fonction d'un collègue n'est pas encore sur `main`, coder contre le contrat avec un stub ou un mock dans ses tests.

## Références

- J.-F. Coeurjolly (2000), *Simulation and identification of the fractional Brownian motion: a bibliographical and comparative study*, Journal of Statistical Software 5(7).
- R. Cont (2005), *Long range dependence in financial markets*, Fractals in Engineering, Springer, p. 159-179.
- A. W. Lo (1991), *Long-term memory in stock market prices*, Econometrica 59(5).
