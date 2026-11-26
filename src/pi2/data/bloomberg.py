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
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# tout ce que Bloomberg (ou Excel) peut mettre quand il n'y a pas de valeur
VALEURS_MANQUANTES = {"", "#N/A N/A", "#N/A", "N/A", "NA", "NAN", "NULL", "-", "#VALUE!", "#N/A REQUESTING DATA..."}

# noms de colonne qu'on accepte pour le prix de clôture
NOMS_COLONNE_PRIX = {"px_last", "last price", "last_price", "close", "px last"}


# ---------------------------------------------------------------------------
# petites fonctions "privées" (le _ devant = utilisées seulement dans ce fichier)
# ---------------------------------------------------------------------------

def _deviner_separateur(premieres_lignes: list[str]) -> str:
    """Devine le séparateur d'un CSV en comptant les caractères candidats.

    On compte ";" et tabulations en premier : si un fichier est en ";", il a
    sûrement aussi des virgules décimales, donc compter les "," ne marcherait pas.
    """
    texte = "\n".join(premieres_lignes)
    if texte.count(";") > 0:
        return ";"
    if texte.count("\t") > 0:
        return "\t"
    return ","


def _lire_brut(path: Path) -> pd.DataFrame:
    """Lit le fichier tel quel, sans en-tête, tout en texte (on nettoie après)."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        # header=None car on ne sait pas encore à quelle ligne est le vrai en-tête
        return pd.read_excel(path, header=None, dtype=object)

    # encodage : utf-8-sig enlève le BOM qu'Excel ajoute parfois, sinon latin-1
    # (vieux exports Windows avec des accents)
    for encodage in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=encodage, newline="") as f:
                lignes = f.read().splitlines()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Impossible de lire {path} (encodage inconnu)")

    # Au début j'utilisais pd.read_csv, mais les lignes d'en-tête Bloomberg
    # ("Security", "Start Date"...) n'ont pas le même nombre de colonnes que le
    # tableau, et pandas sautait alors des lignes de données sans rien dire.
    # Avec le module csv on lit ligne par ligne puis on complète les lignes trop
    # courtes avec des "" pour avoir un tableau rectangulaire.
    lignes = [l for l in lignes if l.strip()]          # on enlève les lignes vides
    sep = _deviner_separateur(lignes[:20])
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
    if valeur is None:
        return np.nan
    if isinstance(valeur, (int, float, np.integer, np.floating)):
        return float(valeur)
    s = str(valeur).strip().replace(" ", "").replace(" ", "")  # espaces insécables (Excel FR)
    if s.upper() in VALEURS_MANQUANTES:
        return np.nan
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


def _vers_dates(colonne: pd.Series) -> pd.Series:
    """Convertit la colonne Date en datetime.

    Trois cas rencontrés :
      - Excel donne déjà des datetime -> rien à faire
      - Excel donne parfois le numéro de série (ex 45000 = nombre de jours depuis 1899-12-30)
      - CSV : texte, en ISO (2026-11-30) ou à la française (30/11/2026)
    """
    if pd.api.types.is_datetime64_any_dtype(colonne):
        return colonne

    # Excel lu avec dtype=object : la colonne contient des objets datetime python.
    # Attention piège : si on les passe en texte on obtient "2024-01-03 00:00:00"
    # et le parseur "jour d'abord" en dessous le lisait comme le 1er mars !
    # (bug trouvé grâce à test_xlsx). Donc on les convertit directement.
    non_vides = colonne.dropna()
    # (pd.Timestamp hérite de datetime, lui-même de date, donc un seul test suffit)
    if len(non_vides) > 0 and non_vides.map(lambda v: isinstance(v, (date, np.datetime64))).all():
        return pd.to_datetime(colonne, errors="coerce")

    texte = colonne.astype(str).str.strip()

    # cas numéro de série Excel (que des chiffres)
    nombres = pd.to_numeric(texte, errors="coerce")
    if nombres.notna().mean() > 0.9:
        return pd.to_datetime(nombres, unit="D", origin="1899-12-30", errors="coerce")

    # format ISO yyyy-mm-dd, avec ou sans heure (le plus sûr, pas d'ambiguïté jour/mois)
    iso = pd.to_datetime(texte, format="ISO8601", errors="coerce")
    if iso.notna().mean() > 0.9:
        return iso

    # sinon on suppose jour/mois/année (export sur un PC en français)
    return pd.to_datetime(texte, dayfirst=True, format="mixed", errors="coerce")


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
    #N/A...) sont supprimées.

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
        # pas de nom reconnu : si il y a juste 1 autre colonne non vide, c'est le prix
        autres = [i for i, c in enumerate(noms) if i != i_date and c not in ("", "nan", "none")]
        if len(autres) != 1:
            raise ValueError(f"Colonne PX_LAST introuvable dans {path.name} (colonnes : {noms})")
        i_prix = autres[0]

    # 3) conversion des types
    dates = _vers_dates(df.iloc[:, i_date])
    prix = df.iloc[:, i_prix].map(_vers_float).astype(float)

    propre = pd.DataFrame({"px_last": prix.to_numpy()}, index=pd.DatetimeIndex(dates, name="date"))

    # 4) nettoyage : pas de date, pas de prix -> on enlève
    propre = propre[propre.index.notna()]
    propre = propre.dropna(subset=["px_last"])

    # 5) tri + doublons. Si une date apparaît 2 fois on garde la dernière ligne
    # (en général c'est une correction ou un recollement de deux exports)
    propre = propre.sort_index()
    propre = propre[~propre.index.duplicated(keep="last")]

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
    prices = pd.Series(prices, dtype=float)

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
