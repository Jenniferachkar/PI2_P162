# Compte rendu individuel : Jennifer El Achkar

Période : du 7 novembre au 1er décembre 2026. Rôle : socle du dépôt, données Bloomberg, coordination de l'équipe.

> [À VÉRIFIER : les heures du tableau sont le budget prévu par la grille de l'équipe. Je dois confirmer ou corriger chaque ligne avec mon temps réel avant l'envoi.]

## 1. Résumé

- J'ai créé le dépôt GitHub privé de l'équipe : arborescence, contrat d'interface (une fonction « vide » documentée par module), README avec les règles Git, configuration de pytest.
- J'ai codé `pi2.data.bloomberg`. Il lit les exports Bloomberg (CSV ou Excel, PC en français ou en anglais) et calcule les rendements et les proxys de volatilité.
- J'ai écrit `scripts/prepare_data.py`, qui transforme tous les exports de `data/raw/` en séries propres pour les estimateurs.
- 50 tests automatiques passent : 26 pour mon module, 24 pour le contrat d'interface.
- Coordination : planning jusqu'à la réunion n°3 avec les risques, compte rendu du 2 décembre et export Word automatique.

## 2. Tableau des tâches

Le dépôt a été mis en ligne le 30/11, donc tous les commits sont datés du 30/11. [À VÉRIFIER : expliquer ici, honnêtement, ce qui a été fait avant le 30/11 et avec quelle preuve (messages Teams, premier compte rendu, séance Bloomberg...). Les commits ne prouvent que le travail du 30/11.]

| Date | Tâche | Détail | Heures | Preuve (commit ou PR) |
|---|---|---|---|---|
| [À VÉRIFIER] | Création du dépôt privé, README, conventions, accès tuteur | Arborescence, stubs du contrat, pyproject, .gitignore (données exclues), test du contrat | 3 | commit du 30/11 `99e4203` |
| [À VÉRIFIER] | Extraction des données journalières Bloomberg (salle des Terrasses) | [À VÉRIFIER : export fait ou pas encore ? tickers, période] | 3 | [À VÉRIFIER : pas de commit possible, les données ne vont pas dans git] |
| [À VÉRIFIER] | Module data : chargeur, rendements, proxys de volatilité | `load_bloomberg_csv`, `compute_returns`, `volatility_proxies`, `prepare_data.py` | 9 | commits du 30/11 `fe98404`, `af91036`, `33394b8`, `99ae901`, `5aa9341` |
| [À VÉRIFIER] | Tests du module data | 26 tests sur des fichiers synthétiques | 3 | mêmes commits |
| [À VÉRIFIER] | Coordination, planning, risques, chat Teams | `reports/planning.md`, messages sur le chat Teams | 4 | commit du 30/11 `32a9b8a` |
| [À VÉRIFIER] | Revue des PR et intégration | Relecture et fusion des branches de l'équipe | 4 | [À VÉRIFIER : numéros des PR fusionnées] |
| [À VÉRIFIER] | Assemblage et rédaction du compte rendu final | `reports/CR_2026-12-02.md`, script d'export Word | 6 | commits du 30/11 `28440fb`, `54614a5` |
| [À VÉRIFIER] | Mise à jour du compte rendu existant | Nouvelle mise en page, tableau de répartition, certification Bloomberg [À VÉRIFIER : intitulé] | 3 | commit du 30/11 `54614a5` |
| | **Total** | | **35** | |

## 3. Explication détaillée

### 3.1 Le dépôt et le contrat d'interface

On est cinq à coder en même temps, mais nos parties dépendent les unes des autres : Alexis a besoin des estimateurs de Mathias pour son Monte Carlo, Rayan a besoin de la simulation d'Alexis, Ilyasse et Rayan ont besoin de mes données. Pour ne pas s'attendre, on a fixé dès le début un contrat d'interface : le nom exact de chaque fonction, ses arguments et ce qu'elle renvoie. J'ai créé un fichier par module avec des fonctions vides (stubs) qui respectent ce contrat. Chacun peut donc coder contre les fonctions des autres, avec un mock dans ses tests, même si elles ne sont pas encore écrites.

Pour que personne ne casse le contrat par erreur, j'ai écrit `tests/test_structure.py` : pour chaque fonction, il vérifie que le module s'importe et que les arguments sont les bons, dans le bon ordre. Si quelqu'un renomme un argument, le test échoue tout de suite.

Autres choix :
- structure `src/` : le code est dans `src/pi2/` et pytest est configuré pour le trouver (`pythonpath = ["src"]`), donc pas besoin d'installer le package pour lancer les tests ;
- données exclues de git (`data/raw/*` dans le `.gitignore`), parce que les conditions d'utilisation de Bloomberg interdisent de diffuser les données ;
- une branche et des fichiers par personne, ce qui évite presque tous les conflits Git.

### 3.2 Le chargeur Bloomberg (`load_bloomberg_csv`)

Je n'ai pas encore eu de vrai export entre les mains pour écrire le code. J'ai donc listé les formats qu'on risque d'avoir selon la manière d'exporter (Excel avec BDH, copier-coller dans un CSV, PC en français ou en anglais), et j'ai écrit un test pour chacun :

| Cas possible | Ce que fait le code |
|---|---|
| Séparateur `,` `;` ou tabulation | On essaie chaque séparateur et on garde celui qui donne une ligne d'en-tête propre (une case « Date » et une case « PX_LAST »). |
| Virgule décimale, milliers séparés par des espaces (y compris les espaces insécables d'Excel en français), un point ou une virgule | On enlève les espaces. Si `,` et `.` sont tous les deux présents, le dernier des deux est le séparateur décimal. |
| Lignes d'info Bloomberg au-dessus du tableau | On cherche la ligne qui contient « Date ». Le fichier est lu ligne par ligne avec le module `csv`, car `pd.read_csv` sautait des lignes de données quand les lignes d'info n'avaient pas le même nombre de colonnes. |
| Dates ISO, françaises (jour/mois), américaines (mois/jour) ou numéros de série Excel | Voir plus bas. |
| `#N/A`, cases vides, dates en double ou dans le désordre | Les lignes sans prix sont supprimées. Pour un doublon, on garde la dernière ligne du fichier, puis on trie par date. Une valeur illisible qui n'est pas un #N/A est aussi supprimée, mais avec un warning, pour ne pas avoir de trous dans la série sans le savoir. |

Le résultat est toujours le même : un `DataFrame` indexé par date (trié, sans doublon) avec une colonne `px_last`.

**Les dates, la partie la plus délicate.** On essaie dans l'ordre : objets date d'Excel, numéros de série Excel (seulement entre 20000 et 80000, soit 1954-2119), format ISO, puis les formats « à slash ». Pour ces derniers, chaque format (jour/mois, mois/jour...) est testé de façon stricte sur toute la colonne. Si plusieurs formats marchent (par exemple 01/02/2024, 01/03/2024... se lisent dans les deux sens), on garde celui où les dates se suivent de plus près : ce sont des données journalières, l'écart médian doit être d'environ 1 jour, alors que lu dans le mauvais sens on sauterait d'un mois à chaque ligne.

**Bugs trouvés grâce aux tests et à la relecture.**
- Dans un fichier Excel, les dates arrivent comme objets `datetime`. Une fois passées en texte (« 2024-01-03 00:00:00 »), elles étaient lues jour d'abord, donc comme le 1er mars (commit `af91036`).
- Ma première version utilisait `dayfirst=True`. Pandas l'applique case par case : sur un fichier américain, 11/29 était bien lu (pas de mois 29) mais 12/02 devenait le 12 février. Les dates étaient mélangées sans aucune erreur (commit `99ae901`).
- Je triais avant d'enlever les doublons. Comme le tri de pandas n'est pas « stable », la ligne gardée était au hasard dès qu'il y avait beaucoup de doublons. Mon test n'avait que 5 lignes, donc il ne le voyait pas ; il y a maintenant un test à 28 doublons.
- L'espace fine insécable (U+202F), que Windows 11 en français met entre les milliers, n'était pas enlevée : les prix au-dessus de 1000 disparaissaient.

### 3.3 Rendements et proxys de volatilité

- **Log-rendements** : r_t = ln(P_t) - ln(P_{t-1}). On les préfère aux rendements simples pour deux raisons : ils s'additionnent dans le temps (la somme des r_t donne ln(P_fin / P_début)), et le log-prix est la « trajectoire » qu'on donne aux estimateurs par variations discrètes. Le premier jour n'a pas de rendement : il est supprimé. Si un prix est négatif ou nul, la fonction s'arrête avec un message clair au lieu de renvoyer des NaN.
- **Proxys de volatilité** (d'après Cont 2005, la mémoire est dans les amplitudes, pas dans les signes) : |r_t|, r_t², et la variance réalisée glissante rv_t, c'est-à-dire la somme des r² sur les 20 derniers jours (environ un mois de bourse). J'ai mis `min_periods = window` : les 19 premières valeurs restent NaN, plutôt qu'une « variance sur 20 jours » calculée en réalité sur 3 jours.

### 3.4 Script `prepare_data.py`

Il traite tous les fichiers de `data/raw/` et écrit pour chacun `data/processed/<nom>.csv` (colonnes `px_last, log_price, r, abs_r, r2, rv`), plus un `summary.csv` : dates, nombre de jours, nombre d'années, moyenne, écart-type, min et max des rendements. Ce résumé permet de vérifier d'un coup d'œil que l'export est bon (10 ans de données journalières, c'est environ 2 500 jours). Un fichier cassé est signalé mais n'empêche pas de traiter les autres. Si deux fichiers ont le même nom (par exemple cac.csv et cac.xlsx), l'extension est ajoutée au nom de sortie pour qu'aucun n'écrase l'autre. Les chemins sont calculés à partir de l'emplacement du script : aucun chemin absolu, ça marche sur tous les PC.

## 4. Résultats

- Tests : `pytest` donne 50 tests réussis (26 dans `test_bloomberg.py`, 24 dans `test_structure.py`).
- Données : [À COMPLÉTER après l'export Bloomberg : coller ici le tableau data/processed/summary.csv.]
- Rendu : `reports/planning.md`, `reports/CR_2026-12-02.md` et sa version Word, générée par `python scripts/build_cr_docx.py`.

## 5. Difficultés et limites

- Je n'ai pas encore testé le chargeur sur un vrai export de la salle Bloomberg : les tests utilisent des fichiers qui imitent les formats connus. Si un nouveau format apparaît, il faudra ajouter un test.
- Le choix entre jour/mois et mois/jour repose sur le fait que les données sont journalières. Sur des données mensuelles avec des dates toutes ambiguës, le choix pourrait être faux.
- Un prix américain sans décimales avec une virgule pour les milliers (« 4,742 ») serait lu comme 4,742. Ça ne devrait pas arriver avec PX_LAST, qui a toujours des décimales, mais c'est une limite.
- Supprimer les jours sans prix revient à calculer les rendements d'un jour de cotation au suivant : un rendement après un long week-end couvre plusieurs jours calendaires.
- Données journalières seulement : pas de microstructure, il faudra LOBSTER ou l'intraday Bloomberg.

## 6. Prochaines étapes

1. Fusionner les PR de l'équipe dès que leurs tests passent, pour remplacer les stubs par le vrai code sur `main`.
2. Lancer `prepare_data.py` sur le vrai export Bloomberg et vérifier le résumé.
3. Écrire un chargeur LOBSTER (fichiers message et orderbook) et le tester sur les fichiers d'exemple gratuits du site LOBSTER, pour être prêts quand les vraies données arriveront.
4. Préparer le compte rendu n°3 et l'envoyer vers le 13-14 décembre.

## 7. Total d'heures

35 h sur la période (S1 : 10 h, S2 : 10 h, S3 : 10 h, S4 : 5 h). [À VÉRIFIER : budget à confirmer avec mes heures réelles.]
