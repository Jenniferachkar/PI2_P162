"""Chargement des exports Bloomberg (PX_LAST journalier), rendements et proxys de volatilité.

Responsable : Jennifer.

Les fichiers viennent du terminal Bloomberg de la salle des Terrasses. Selon la
façon dont on exporte (Excel avec BDH, "copier-coller" dans un CSV, PC en
français ou en anglais...) le format change pas mal, donc le chargeur essaie
d'être tolérant :
    - CSV avec "," ";" ou tabulation comme séparateur, ou fichier .xlsx
    - virgule décimale (101,25) ou point (101.25)
    - lignes d'en-tête Bloomberg au-dessus du tableau (Security, Start Date...)
    - valeurs manquantes (#N/A N/A, #N/A, vide...)
    - dates en double ou dans le désordre

Ce qu'on renvoie est toujours pareil : un DataFrame indexé par date (trié) avec
une seule colonne "px_last". Comme ça les autres modules n'ont pas à se soucier
du format d'origine.
"""

from __future__ import annotations

import csv
import re
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# tout ce que Bloomberg (ou Excel) peut mettre quand il n'y a pas de valeur
VALEURS_MANQUANTES = {"", "#N/A N/A", "#N/A", "N/A", "NA", "NAN", "NAT", "NONE", "NULL", "-",
                      "#VALUE!", "#N/A REQUESTING DATA...", "#N/A INVALID SECURITY"}

# noms de colonne qu'on accepte pour le prix de clôture
NOMS_COLONNE_PRIX = {"px_last", "last price", "last_price", "close", "px last"}

# formats de date "à slash" qu'on teste quand ce n'est pas de l'ISO.
# Le jour d'abord en premier (PC en français), puis le format américain.
FORMATS_DATE = ["%d/%m/%Y", "%m/%d/%Y", "%d/%m/%y", "%m/%d/%y", "%d.%m.%Y", "%d-%m-%Y"]

# un numéro de série Excel "normal" : 20000 = 1954, 80000 = 2119.
# Au-delà c'est sûrement autre chose (par ex. une date écrite 20240102)
SERIE_EXCEL_MIN, SERIE_EXCEL_MAX = 20000, 80000


# ---------------------------------------------------------------------------
# petites fonctions "privées" (le _ devant = utilisées seulement dans ce fichier)
# ---------------------------------------------------------------------------

def _est_manquant(valeur) -> bool:
    """True si la case est vide ou contient un code "pas de valeur" (#N/A...)."""
    if valeur is None:
        return True
    if isinstance(valeur, float) and np.isnan(valeur):
        return True
    return str(valeur).strip().upper() in VALEURS_MANQUANTES


def _choisir_separateur(lignes: list[str]) -> str:
    """Trouve le séparateur du CSV en cherchant la ligne d'en-tête du tableau.

    Ma 1re version comptait juste les ";" dans le fichier, mais un seul ";" dans
    une ligne de titre Bloomberg (ex "Fields: PX_LAST; PX_VOLUME") suffisait à
    tout casser. Maintenant on essaie chaque séparateur et on garde celui qui
    donne une ligne avec une case "Date" ET au moins une autre case remplie.
    On teste ";" avant "," : un fichier en ";" a souvent des virgules décimales.
    """
    for sep in (";", "\t", ","):
        for rangee in csv.reader(lignes[:50], delimiter=sep):
            cellules = [c.strip().lower() for c in rangee]
            if ("date" in cellules or "dates" in cellules) and sum(1 for c in cellules if c) >= 2:
                return sep
    return ","   # par défaut ; de toute façon _trouver_ligne_entete plantera avec un message clair


def _lire_texte(path: Path) -> list[str]:
    """Lit un fichier texte en essayant plusieurs encodages."""
    debut = path.read_bytes()[:2]
    # Excel "Texte Unicode (*.txt)" écrit en UTF-16 (le fichier commence par FF FE ou FE FF)
    if debut in (b"\xff\xfe", b"\xfe\xff"):
        encodages = ("utf-16",)
    else:
        # utf-8-sig enlève le BOM qu'Excel ajoute parfois, sinon latin-1 (vieux exports Windows)
        encodages = ("utf-8-sig", "latin-1")
    for encodage in encodages:
        try:
            with open(path, encoding=encodage, newline="") as f:
                return f.read().splitlines()
        except UnicodeError:
            continue
    raise ValueError(f"Impossible de lire {path} (encodage inconnu)")


def _lire_brut(path: Path) -> pd.DataFrame:
    """Lit le fichier tel quel, sans en-tête (on nettoie après)."""
    if path.suffix.lower() == ".xlsx":
        # header=None car on ne sait pas encore à quelle ligne est le vrai en-tête
        return pd.read_excel(path, header=None, dtype=object)

    # Au début j'utilisais pd.read_csv, mais les lignes d'en-tête Bloomberg
    # ("Security", "Start Date"...) n'ont pas le même nombre de colonnes que le
    # tableau, et pandas sautait alors des lignes de données sans rien dire.
    # Avec le module csv on lit ligne par ligne puis on complète les lignes trop
    # courtes avec des "" pour avoir un tableau rectangulaire.
    lignes = [l for l in _lire_texte(path) if l.strip()]   # on enlève les lignes vides
    sep = _choisir_separateur(lignes)
    rangees = list(csv.reader(lignes, delimiter=sep))
    if not rangees:
        return pd.DataFrame()
    largeur = max(len(r) for r in rangees)
    rangees = [r + [""] * (largeur - len(r)) for r in rangees]
    return pd.DataFrame(rangees, dtype=object)


def _trouver_ligne_entete(brut: pd.DataFrame) -> int:
    """Renvoie l'indice de la ligne qui contient "Date" (= le vrai en-tête du tableau)."""
    for i in range(min(len(brut), 50)):
        cellules = [str(c).strip().lower() for c in brut.iloc[i].tolist()]
        if "date" in cellules or "dates" in cellules:
            return i
    raise ValueError("Pas de colonne 'Date' trouvée dans les 50 premières lignes du fichier")


def _vers_float(valeur) -> float:
    """Convertit un prix écrit en texte en float ("1 234,56", "1,234.56", "101.2"...).

    Règle utilisée : si on a à la fois "," et ".", le DERNIER des deux est le
    séparateur décimal et l'autre sert pour les milliers.
    """
    if _est_manquant(valeur):
        return np.nan
    if isinstance(valeur, (int, float, np.integer, np.floating)):
        return float(valeur)
    # on enlève tous les espaces. \s couvre aussi les espaces "invisibles" d'Excel FR :
    # l'insécable   et l'insécable fine   que Windows 11 met entre les milliers
    # (sans ça "7 543,18" devenait NaN et la ligne disparaissait). Et l'apostrophe
    # suisse 1'234.50 au passage.
    s = re.sub(r"[\s']", "", str(valeur))
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")   # format européen 1.234,56
        else:
            s = s.replace(",", "")                     # format US 1,234.56
    else:
        s = s.replace(",", ".")                        # 101,25 -> 101.25
    try:
        return float(s)
    except ValueError:
        return np.nan


def _serie_excel_vers_date(n: float) -> pd.Timestamp:
    """Numéro de série Excel -> date (Excel compte les jours depuis le 30/12/1899)."""
    if SERIE_EXCEL_MIN < n < SERIE_EXCEL_MAX:
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(n))
    return pd.NaT


def _une_date_excel(v) -> pd.Timestamp:
    """Convertit UNE case d'une colonne Excel : objet date, numéro de série, ou rien."""
    # (pd.Timestamp hérite de datetime, lui-même de date, donc un seul test suffit)
    if isinstance(v, (date, np.datetime64)):
        return pd.Timestamp(v)
    n = pd.to_numeric(v, errors="coerce")
    if pd.notna(n):
        return _serie_excel_vers_date(n)
    return pd.NaT   # du texte au milieu des dates (une note en bas de la feuille...)


def _vers_dates(colonne: pd.Series) -> pd.Series:
    """Convertit la colonne Date en datetime (NaT pour les cases vides ou illisibles).

    Cas possibles :
      - Excel donne des objets datetime (parfois mélangés avec des numéros de série)
      - Excel donne le numéro de série (ex 45000 = nombre de jours depuis 1899-12-30)
      - CSV : texte en ISO (2026-11-30), à la française (30/11/2026) ou à
        l'américaine (11/30/2026)

    Les pourcentages "> 90 %" sont calculés seulement sur les cases remplies :
    sinon un export BDH avec 2 titres (le 1er a un historique plus court, donc
    plein de cases vides) faisait rater la détection.
    """
    if pd.api.types.is_datetime64_any_dtype(colonne):
        return colonne

    resultat = pd.Series(pd.NaT, index=colonne.index, dtype="datetime64[ns]")
    remplies = ~colonne.map(_est_manquant)
    if not remplies.any():
        return resultat
    valeurs = colonne[remplies]

    # --- cas Excel : objets date. ---
    # Piège trouvé grâce à test_xlsx : si on passe ces objets en texte on obtient
    # "2024-01-03 00:00:00", que le parseur "jour d'abord" lisait comme le 1er mars !
    # Donc on les convertit case par case, sans repasser par du texte.
    # Dès qu'il y a un objet date, c'est une colonne Excel : les autres cases sont
    # soit des numéros de série, soit des notes (-> NaT + warning plus loin).
    if valeurs.map(lambda v: isinstance(v, (date, np.datetime64))).any():
        resultat[remplies] = valeurs.map(_une_date_excel).astype("datetime64[ns]")
        return resultat

    texte = valeurs.astype(str).str.strip()

    # --- cas numéro de série Excel (que des nombres dans la bonne plage) ---
    nombres = pd.to_numeric(texte, errors="coerce")
    if nombres.between(SERIE_EXCEL_MIN, SERIE_EXCEL_MAX).mean() > 0.9:
        resultat[remplies] = nombres.map(_serie_excel_vers_date).astype("datetime64[ns]")
        return resultat

    # --- cas ISO yyyy-mm-dd (avec ou sans heure, ou 20240102) : pas d'ambiguïté ---
    iso = pd.to_datetime(texte, format="ISO8601", errors="coerce")
    if iso.notna().mean() > 0.9:
        resultat[remplies] = iso
        return resultat

    # --- cas jour/mois ou mois/jour ---
    # Avant j'utilisais dayfirst=True, mais pandas le fait case par case : sur un
    # fichier américain, "11/29/2024" était bien lu (pas de mois 29) mais
    # "12/02/2024" devenait le 12 février. Les dates étaient mélangées sans erreur !
    # Maintenant on teste chaque format en STRICT sur toute la colonne.
    candidats = {}
    for fmt in FORMATS_DATE:
        essai = pd.to_datetime(texte, format=fmt, errors="coerce")
        if essai.notna().mean() > 0.9:
            candidats[fmt] = essai
    if not candidats:
        exemple = texte.iloc[0]
        raise ValueError(f"Format de date non reconnu (exemple : {exemple!r})")

    # Si plusieurs formats marchent (ex : 01/02/2024, 01/03/2024... qui se lisent
    # dans les deux sens), on prend celui où les dates se suivent de plus près :
    # ce sont des données JOURNALIÈRES, donc l'écart médian doit être ~1 jour
    # (alors que lu dans le mauvais sens on saute d'un mois à chaque ligne).
    # En cas d'égalité, min() garde le premier, donc le format français.
    def ecart_median(dates: pd.Series) -> pd.Timedelta:
        return dates.dropna().diff().abs().median()

    meilleur = min(candidats, key=lambda f: ecart_median(candidats[f]))
    resultat[remplies] = candidats[meilleur]
    return resultat


# ---------------------------------------------------------------------------
# fonctions du contrat d'interface
# ---------------------------------------------------------------------------

def load_bloomberg_csv(path: str | Path) -> pd.DataFrame:
    """Lit un export Bloomberg (CSV ou xlsx) et renvoie une série de prix propre.

    Paramètres
    ----------
    path : chemin du fichier (colonnes "Date" et "PX_LAST" attendues)

    Retour
    ------
    pd.DataFrame avec un DatetimeIndex trié (nommé "date"), sans doublon,
    et une seule colonne float "px_last". Les lignes sans prix (jours fériés,
    #N/A...) sont supprimées. S'il y a des valeurs qu'on n'arrive pas à lire
    (ni vides ni #N/A), elles sont aussi supprimées mais avec un warning.

    Exceptions
    ----------
    FileNotFoundError si le fichier n'existe pas, ValueError si on ne trouve
    pas les colonnes ou s'il ne reste aucune donnée.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    brut = _lire_brut(path)
    if brut.empty:
        raise ValueError(f"{path.name} est vide")

    # 1) on repère la ligne d'en-tête, on garde ses noms et les lignes en dessous
    i_entete = _trouver_ligne_entete(brut)
    noms = [str(c).strip().lower() for c in brut.iloc[i_entete].tolist()]
    df = brut.iloc[i_entete + 1:]

    # 2) on trouve la colonne de date et celle du prix.
    # On travaille avec les POSITIONS des colonnes et pas leurs noms : un export
    # BDH avec plusieurs titres côte à côte a plusieurs colonnes "Date" et
    # "PX_LAST", et df["date"] renverrait alors plusieurs colonnes d'un coup.
    # Dans ce cas on prend le premier titre (un fichier = une série, c'est plus simple).
    i_date = next(i for i, c in enumerate(noms) if c in ("date", "dates"))
    i_prix_possibles = [i for i, c in enumerate(noms) if c in NOMS_COLONNE_PRIX and i > i_date]
    if i_prix_possibles:
        i_prix = i_prix_possibles[0]
    else:
        # pas de nom reconnu : s'il y a juste 1 autre colonne avec un titre, on
        # suppose que c'est le prix ("nan"/"none" = case d'en-tête vide venant d'Excel)
        autres = [i for i, c in enumerate(noms) if i != i_date and c not in ("", "nan", "none")]
        if len(autres) != 1:
            raise ValueError(f"Colonne PX_LAST introuvable dans {path.name} (colonnes : {noms})")
        i_prix = autres[0]

    # 3) conversion des types
    dates_brutes = df.iloc[:, i_date]
    prix_bruts = df.iloc[:, i_prix]
    dates = _vers_dates(dates_brutes)
    prix = prix_bruts.map(_vers_float).astype(float)

    # 4) on prévient si des valeurs ont été jetées alors qu'elles n'étaient pas
    # vides ni #N/A : ça veut dire un format qu'on ne gère pas, et sans ce warning
    # on aurait des trous dans la série sans le savoir
    prix_illisibles = prix.isna() & ~prix_bruts.map(_est_manquant)
    dates_illisibles = dates.isna() & ~dates_brutes.map(_est_manquant)
    for quoi, masque, bruts in (("prix", prix_illisibles, prix_bruts), ("date", dates_illisibles, dates_brutes)):
        if masque.any():
            warnings.warn(
                f"{path.name} : {int(masque.sum())} {quoi}(s) illisible(s) ignoré(s), "
                f"par exemple {bruts[masque].iloc[0]!r}"
            )

    # .to_numpy() obligatoire : sinon pandas essaie d'aligner sur l'ancien index
    # (les numéros de ligne 3, 4, 5...) et on se retrouve avec que des NaN
    propre = pd.DataFrame({"px_last": prix.to_numpy()}, index=pd.DatetimeIndex(dates.to_numpy(), name="date"))

    # 5) nettoyage : pas de date, pas de prix -> on enlève
    propre = propre[propre.index.notna()]
    propre = propre.dropna(subset=["px_last"])

    # 6) doublons PUIS tri. Si une date apparaît 2 fois on garde la dernière ligne
    # du fichier (en général c'est une correction ou un recollement de deux exports).
    # Il faut enlever les doublons AVANT de trier : le tri par défaut de pandas
    # n'est pas "stable", donc après le tri on ne sait plus quelle ligne était la dernière.
    propre = propre[~propre.index.duplicated(keep="last")]
    propre = propre.sort_index(kind="stable")

    if propre.empty:
        raise ValueError(f"Aucune donnée exploitable dans {path.name}")
    return propre


def compute_returns(prices: pd.Series | pd.DataFrame, kind: str = "log") -> pd.Series:
    """Calcule les rendements à partir d'une série de prix.

    kind = "log"    : r_t = ln(P_t) - ln(P_{t-1})   (ceux qu'on utilise pour H)
    kind = "simple" : r_t = P_t / P_{t-1} - 1

    On accepte une Series ou le DataFrame renvoyé par load_bloomberg_csv
    (on prend alors la colonne "px_last"). La première valeur (qui n'a pas de
    veille) est supprimée, donc le résultat a une ligne de moins que les prix.
    """
    if isinstance(prices, pd.DataFrame):
        if "px_last" in prices.columns:
            prices = prices["px_last"]
        elif prices.shape[1] == 1:
            prices = prices.iloc[:, 0]
        else:
            raise ValueError("DataFrame avec plusieurs colonnes : passer directement la Series des prix")
    prices = pd.Series(prices, dtype=float)   # on force en float (si on reçoit une liste ou des entiers)

    if kind == "log":
        # le log n'existe pas pour un prix <= 0, on préfère planter avec un message clair
        if (prices <= 0).any():
            raise ValueError("Prix négatifs ou nuls : impossible de calculer des log-rendements")
        r = np.log(prices).diff()
    elif kind == "simple":
        r = prices.pct_change()
    else:
        raise ValueError(f"kind doit valoir 'log' ou 'simple', pas {kind!r}")

    r = r.iloc[1:]       # la 1re ligne est forcément NaN (pas de prix la veille)
    r.name = "r"
    return r


def volatility_proxies(returns: pd.Series, window: int = 20) -> pd.DataFrame:
    """Proxys de volatilité calculés à partir des rendements (cf. Cont 2005).

    Colonnes du résultat (même index que returns) :
        abs_r : |r_t|, rendement absolu
        r2    : r_t², rendement au carré
        rv    : variance réalisée glissante = somme des r² sur les `window` derniers
                jours (jour t inclus). Les window-1 premières valeurs sont NaN
                parce qu'on n'a pas encore assez d'historique.

    window = 20 par défaut, soit à peu près un mois de bourse.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window doit être un entier >= 1")

    r = pd.Series(returns, dtype=float)
    r2 = r**2
    return pd.DataFrame(
        {
            "abs_r": r.abs(),
            "r2": r2,
            # min_periods=window : on ne veut pas une "variance réalisée" calculée sur 3 jours
            "rv": r2.rolling(window=window, min_periods=window).sum(),
        },
        index=r.index,
    )
