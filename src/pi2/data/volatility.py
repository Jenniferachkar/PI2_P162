"""Séries de volatilité journalières à partir d'un DataFrame de prix (PX_LAST, OHLC).

Responsable : Rayan.

Fonction du contrat d'interface :
    build_vol_series(df, method, window=21, log=True) -> pd.Series

Méthodes (r = rendement journalier, H/L/O/C = plus haut, plus bas, ouverture, clôture) :
    "rv"        : variance réalisée glissante, sigma_t = racine( (1/w) * somme des r² sur w jours ).
                  C'est la Σr² de volatility_proxies (Jennifer) divisée par w, pour que
                  toutes les méthodes soient à l'échelle d'UN jour (le log ne diffère
                  de log(Σr²) que d'une constante, donc H ne change pas).
    "abs"       : moyenne glissante de |r| sur w jours ; window=1 donne exactement |r|.
    "parkinson" : variance journalière (ln H/L)² / (4 ln 2), moyennée sur w jours puis racine.
    "gk"        : Garman-Klass, 0,5 (ln H/L)² - (2 ln 2 - 1)(ln C/O)², moyennée sur w jours puis racine.

Avec window=1, Parkinson et Garman-Klass donnent une vol JOURNALIÈRE sans lissage :
c'est le meilleur substitut à la variance réalisée intraday qu'on peut avoir avec des
données journalières (le lissage d'une fenêtre glissante biaise H vers le haut aux
petits retards, cf. rough_vol.py).

Cas particuliers (cf. contexte commun) :
    - taux (UST10_YLD) : returns_kind="diff" -> variations de taux r_t = y_t - y_{t-1}
      et range en niveau (H - L) au lieu de ln(H/L) ;
    - prix <= 0 (CL1 le 20/04/2020) : ligne retirée avec un warning (log impossible) ;
    - sauts au roll des futures génériques : jump_threshold=10 met à NaN les rendements
      dont le z-score robuste dépasse 10 (rv et abs seulement : le range intrajournalier
      d'un jour de roll vient d'un seul contrat, il n'est pas touché) ;
    - OHLC absents : ValueError claire, ou repli sur "rv" avec warning si fallback=True.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from pi2.data.bloomberg import volatility_proxies

METHODES = ("rv", "abs", "parkinson", "gk")
TYPES_RENDEMENT = ("log", "simple", "diff")
PERIODES_PAR_AN = 252          # jours de bourse ; mettre 365 pour BTC (cote 7j/7)
_DEUX_LN2_MOINS_1 = 2 * np.log(2.0) - 1
_QUATRE_LN2 = 4 * np.log(2.0)
_MAD_VERS_ECART_TYPE = 1.4826  # MAD * 1,4826 = écart-type pour une loi normale


# ---------------------------------------------------------------------------
# fonctions internes
# ---------------------------------------------------------------------------

def _trouver_colonne(df: pd.DataFrame, nom: str) -> str | None:
    """Nom réel de la colonne `nom` sans tenir compte de la casse (PX_LAST ou px_last)."""
    for col in df.columns:
        if str(col).strip().upper() == nom:
            return col
    return None


def _preparer(df: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Renvoie un DataFrame trié, colonnes renommées en PX_LAST, PX_OPEN, PX_HIGH, PX_LOW."""
    if isinstance(df, pd.Series):
        df = df.to_frame("PX_LAST")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un DataFrame (sortie de load_asset) ou une Series de prix")
    colonnes = {}
    for nom in ("PX_LAST", "PX_OPEN", "PX_HIGH", "PX_LOW"):
        reel = _trouver_colonne(df, nom)
        if reel is not None:
            colonnes[reel] = nom
    if "PX_LAST" not in colonnes.values():
        if df.shape[1] == 1:
            colonnes = {df.columns[0]: "PX_LAST"}
        else:
            raise ValueError(f"colonne PX_LAST introuvable (colonnes : {list(df.columns)})")
    propre = df[list(colonnes)].rename(columns=colonnes).apply(pd.to_numeric, errors="coerce")
    if not propre.index.is_monotonic_increasing:
        propre = propre.sort_index(kind="stable")
    return propre


def _retirer_prix_non_positifs(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Le log n'existe pas pour un prix <= 0 : on retire la ligne et on prévient."""
    masque = (df[colonnes] <= 0).any(axis=1)
    if masque.any():
        exemple = df.index[masque][0]
        warnings.warn(
            f"{int(masque.sum())} ligne(s) avec un prix <= 0 retirée(s) (ex. {exemple}) : "
            "log impossible (cas connu : CL1 le 20/04/2020)",
            RuntimeWarning,
            stacklevel=3,
        )
        df = df[~masque]
    return df


def _rendements(close: pd.Series, kind: str) -> pd.Series:
    """Rendement journalier selon le type demandé (la 1re valeur, sans veille, est retirée)."""
    if kind == "log":
        r = np.log(close).diff()
    elif kind == "simple":
        r = close.pct_change()
    else:  # "diff" : variation de niveau (taux)
        r = close.diff()
    return r.iloc[1:]


def sauts_suspects(r: pd.Series, seuil: float = 10.0) -> pd.Series:
    """True pour les rendements dont le z-score robuste |r - médiane| / (1,4826 MAD) dépasse seuil.

    Sert à repérer les sauts au roll des futures génériques (GC1, CL1, TY1...).
    Un seuil de 10 écarts-types robustes ne retire quasiment jamais un vrai jour de
    marché ; il faut quand même regarder les dates signalées.
    """
    r = pd.Series(r, dtype=float)
    centre = r - r.median()
    mad = centre.abs().median()
    if not mad > 0:
        return pd.Series(False, index=r.index)
    return (centre.abs() / (_MAD_VERS_ECART_TYPE * mad)) > seuil


def _verifier_ohlc(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Met à NaN les lignes OHLC incohérentes (H < L, ou O/C hors de [L, H])."""
    h, l = df["PX_HIGH"], df["PX_LOW"]
    faux = h < l
    for c in ("PX_OPEN", "PX_LAST"):
        if c in colonnes:
            marge = 1e-9 * df[c].abs()
            faux |= (df[c] > h + marge) | (df[c] < l - marge)
    if faux.any():
        warnings.warn(
            f"{int(faux.sum())} ligne(s) OHLC incohérente(s) ignorée(s) (ex. {df.index[faux][0]})",
            RuntimeWarning,
            stacklevel=3,
        )
        df = df.copy()
        df.loc[faux, colonnes] = np.nan
    return df


def _variance_range(df: pd.DataFrame, method: str, kind: str) -> pd.Series:
    """Variance journalière de Parkinson ou de Garman-Klass."""
    colonnes = ["PX_HIGH", "PX_LOW"] + (["PX_OPEN", "PX_LAST"] if method == "gk" else [])
    df = _verifier_ohlc(df, colonnes)
    if kind == "diff":   # taux : range en niveau, pas en log
        etendue = df["PX_HIGH"] - df["PX_LOW"]
        corps = (df["PX_LAST"] - df["PX_OPEN"]) if method == "gk" else None
    else:
        etendue = np.log(df["PX_HIGH"] / df["PX_LOW"])
        corps = np.log(df["PX_LAST"] / df["PX_OPEN"]) if method == "gk" else None
    if method == "parkinson":
        return etendue**2 / _QUATRE_LN2
    # si O et C sont dans [L, H], corps² <= etendue² et la variance GK est >= 0
    return (0.5 * etendue**2 - _DEUX_LN2_MOINS_1 * corps**2).clip(lower=0.0)


# ---------------------------------------------------------------------------
# fonction du contrat d'interface
# ---------------------------------------------------------------------------

def build_vol_series(
    df: pd.DataFrame | pd.Series,
    method: str,
    window: int = 21,
    log: bool = True,
    *,
    returns_kind: str = "log",
    annualize: bool = False,
    periods_per_year: int = PERIODES_PAR_AN,
    fallback: bool = False,
    jump_threshold: float | None = None,
    min_fraction: float = 0.8,
) -> pd.Series:
    """Série de volatilité journalière (ou de log-volatilité) d'un actif.

    Paramètres
    ----------
    df : sortie de load_asset (index de dates, colonne PX_LAST, + PX_OPEN/PX_HIGH/PX_LOW
        si dispo). Casse des noms indifférente. Une Series de prix est acceptée.
    method : "rv", "abs", "parkinson" ou "gk" (voir le docstring du module)
    window : nombre de jours de la fenêtre glissante (1 = pas de lissage)
    log : True -> renvoie log(vol) ; les vols nulles (prix figé, H = L) sont retirées
    returns_kind : "log" (défaut), "simple", ou "diff" pour un taux (UST10_YLD)
    annualize : multiplie la vol par racine(periods_per_year)
    periods_per_year : 252 (jours de bourse) ou 365 (BTC)
    fallback : si OHLC manquants pour "parkinson"/"gk", replier sur "rv" avec un warning
        au lieu de lever une erreur
    jump_threshold : z-score robuste au-delà duquel un rendement est mis à NaN (sauts de
        roll des futures). None = on garde tout. Concerne "rv" et "abs".
    min_fraction : part minimale de jours valides dans une fenêtre (sinon NaN)

    Retour
    ------
    pd.Series nommée "log_vol_<method>_<window>" (ou "vol_..."), index de dates, sans NaN.
    """
    if method not in METHODES:
        raise ValueError(f"method doit valoir {METHODES}, pas {method!r}")
    if returns_kind not in TYPES_RENDEMENT:
        raise ValueError(f"returns_kind doit valoir {TYPES_RENDEMENT}, pas {returns_kind!r}")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window doit être un entier >= 1")
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction doit être dans ]0, 1]")

    data = _preparer(df)
    min_periods = max(1, math.ceil(min_fraction * window))

    if method in ("parkinson", "gk"):
        requises = ["PX_HIGH", "PX_LOW"] + (["PX_OPEN"] if method == "gk" else [])
        manquantes = [c for c in requises if c not in data.columns or data[c].isna().all()]
        if manquantes:
            message = f"méthode {method!r} impossible : colonne(s) {manquantes} absente(s)"
            if not fallback:
                raise ValueError(message + " (exporter PX_HIGH/PX_LOW/PX_OPEN, ou fallback=True)")
            warnings.warn(message + " -> repli sur 'rv'", RuntimeWarning, stacklevel=2)
            method = "rv"

    colonnes_utilisees = ["PX_LAST"] + (
        ["PX_HIGH", "PX_LOW"] + (["PX_OPEN"] if method == "gk" else [])
        if method in ("parkinson", "gk") else []
    )
    data = data.dropna(subset=["PX_LAST"])
    if returns_kind != "diff":
        data = _retirer_prix_non_positifs(data, colonnes_utilisees)
    if len(data) < window + 1:
        raise ValueError(f"série trop courte ({len(data)} points) pour window = {window}")

    if method in ("rv", "abs"):
        r = _rendements(data["PX_LAST"], returns_kind)
        if jump_threshold is not None:
            sauts = sauts_suspects(r.dropna(), jump_threshold).reindex(r.index, fill_value=False)
            r = r.mask(sauts)
        if method == "rv":
            if r.notna().all():
                # cas sans trou : on réutilise exactement la définition de Jennifer
                variance = volatility_proxies(r, window=int(window))["rv"] / window
            else:
                variance = (r**2).rolling(window, min_periods=min_periods).mean()
            vol = np.sqrt(variance)
        else:
            vol = r.abs().rolling(window, min_periods=min_periods).mean()
    else:
        variance = _variance_range(data, method, returns_kind)
        vol = np.sqrt(variance.rolling(window, min_periods=min_periods).mean())

    # pas de fenêtre incomplète au début de l'historique (comme volatility_proxies)
    vol = vol.iloc[window - 1:]

    if annualize:
        vol = vol * np.sqrt(periods_per_year)

    vol = vol.replace([np.inf, -np.inf], np.nan).dropna()
    nom = f"vol_{method}_{int(window)}"
    if log:
        vol = vol[vol > 0]
        vol = np.log(vol)
        nom = "log_" + nom
    vol.name = nom
    return vol.astype(float)
