"""API unique des estimateurs de H : ``estimate_hurst``.

Responsable : Mathias.

    estimate_hurst(x, method, input="increments", **kw)
        -> dict(H, C, ci_low, ci_high, n)

Méthodes
--------
"cv1", "cv2" : Coeurjolly, filtres a1 / a2, échelle C = 1 CONNUE
                (``estimate_H_known_scale``). Réservés au fBm simulé, normalisé
                B(i/N) : sur des données de marché, C n'est pas 1 et H est faux.
"cv3", "cv4" : Coeurjolly, filtres a1 / a2, C inconnu (``estimate_H_C``,
                régression sur M dilatations, M = 5 par défaut). Ce sont eux
                qu'il faut utiliser sur des données réelles.
"rs"         : R/S (``hurst_rs`` de Rayan ; ``modified=True`` pour Lo).
"gph"        : Geweke et Porter-Hudak (``hurst_gph`` de Rayan).

Convention trajectoire / incréments (point clé)
-----------------------------------------------
Les estimateurs de Coeurjolly s'appliquent à une TRAJECTOIRE x[i] = B(i/N) de
type fBm ; R/S et GPH s'appliquent aux INCRÉMENTS (bruit gaussien fractionnaire).

- ``input="increments"`` (rendements simples ou log, variations de taux) : x est
  la série d'incréments. Pour cv1..cv4 on construit la trajectoire par somme
  cumulée (avec un 0 en tête) ; pour rs et gph on utilise x tel quel. Par défaut
  les incréments sont centrés avant la somme cumulée (``center=True``) : une
  moyenne non nulle ajouterait une tendance linéaire à la trajectoire, que le
  filtre a1 ne supprime pas (a2 la supprime).
- ``input="path"`` (log-volatilité, log-VIX : séries qui SONT déjà une
  trajectoire) : x est la trajectoire. cv1..cv4 l'utilisent telle quelle ; rs et
  gph reçoivent np.diff(x).

C n'est estimé que par cv3 et cv4 (C est alors défini pour la normalisation
B(i/N)). Pour les autres méthodes, C vaut NaN.

Intervalles de confiance
------------------------
Voir ``confidence.py``. Par défaut ("auto") : intervalle asymptotique pour
cv1/cv2 (C = 1 connu), bootstrap par blocs mobiles pour les autres. ``ci=False``
évite le calcul (ci_low = ci_high = NaN).

Données manquantes
------------------
- ``input="increments"`` : les NaN sont retirés (avec un warning).
- ``input="path"`` : les NaN en début et fin de série sont retirés (typique d'une
  vol glissante) ; un NaN au milieu lève ValueError, car retirer un point d'une
  trajectoire crée un faux saut.
- Les valeurs infinies lèvent toujours ValueError. Longueur minimale : 100.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from pi2.estimators.confidence import (
    B_DEFAUT,
    NIVEAU_DEFAUT,
    SEED_DEFAUT,
    asymptotic_ci_known_scale,
    bootstrap_ci,
)
from pi2.estimators.discrete_variations import estimate_H_C, estimate_H_known_scale

# R/S et GPH sont écrits par Rayan : on les importe avec un repli minimal pour
# que l'API marche (et que les tests passent) même si son module est absent.
try:
    from pi2.estimators.benchmarks import hurst_gph, hurst_rs
except ImportError:  # pragma: no cover - dépend de l'état des autres branches
    hurst_rs = hurst_gph = None

METHODS = ("cv1", "cv2", "cv3", "cv4", "rs", "gph")
INPUTS = ("increments", "path")
LONGUEUR_MIN = 100
_FILTRE = {"cv1": "a1", "cv2": "a2", "cv3": "a1", "cv4": "a2"}


# ---------------------------------------------------------------------------
# préparation de l'entrée
# ---------------------------------------------------------------------------

def _nettoyer(x, input: str) -> np.ndarray:
    """Tableau 1D de floats sans NaN, ou ValueError (voir la docstring du module)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x doit être un tableau 1D, reçu {x.ndim} dimensions")
    if np.any(np.isinf(x)):
        raise ValueError("x contient des valeurs infinies")
    manquants = np.isnan(x)
    if manquants.any():
        if input == "increments":
            warnings.warn(
                f"{int(manquants.sum())} NaN retirés de la série d'incréments",
                RuntimeWarning,
                stacklevel=3,
            )
            x = x[~manquants]
        else:
            valides = np.flatnonzero(~manquants)
            if valides.size == 0:
                raise ValueError("x ne contient que des NaN")
            x = x[valides[0] : valides[-1] + 1]
            if np.isnan(x).any():
                raise ValueError(
                    "NaN au milieu de la trajectoire : retirer ou interpoler avant "
                    "(retirer un point créerait un faux saut)"
                )
            if x.size < manquants.size:
                warnings.warn(
                    f"{manquants.size - x.size} NaN retirés au début ou à la fin de la trajectoire",
                    RuntimeWarning,
                    stacklevel=3,
                )
    if x.size < LONGUEUR_MIN:
        raise ValueError(f"série trop courte : {x.size} points, il en faut au moins {LONGUEUR_MIN}")
    if np.ptp(x) == 0:
        raise ValueError("série constante : H n'est pas défini")
    return x


def _trajectoire_depuis_increments(g: np.ndarray, center: bool) -> np.ndarray:
    """Trajectoire x[0] = 0, x[i] = somme des i premiers incréments (centrés si demandé)."""
    if center:
        g = g - g.mean()
    return np.concatenate([[0.0], np.cumsum(g)])


# ---------------------------------------------------------------------------
# estimateurs ponctuels
# ---------------------------------------------------------------------------

def _estimateur(
    method: str, input: str, center: bool, x0: float, M: int, weighted: bool, kw: dict
) -> Callable[[np.ndarray], tuple[float, float]]:
    """Fonction (incréments) -> (H, C) pour la méthode demandée.

    On travaille toujours sur les incréments g : c'est ce qu'on rééchantillonne
    pour le bootstrap. Pour input="path", g = np.diff(x) et la trajectoire est
    reconstruite à partir de x0 (aucun centrage : la trajectoire est donnée).
    """
    if method in _FILTRE:
        filt = _FILTRE[method]

        def chemin(g: np.ndarray) -> np.ndarray:
            if input == "path":
                return np.concatenate([[x0], x0 + np.cumsum(g)])
            return _trajectoire_depuis_increments(g, center)

        if method in ("cv1", "cv2"):
            return lambda g: (estimate_H_known_scale(chemin(g), filt, **kw), float("nan"))
        return lambda g: estimate_H_C(chemin(g), filt, M=M, weighted=weighted, **kw)

    if hurst_rs is None or hurst_gph is None:
        raise ImportError("pi2.estimators.benchmarks (Rayan) est requis pour 'rs' et 'gph'")
    fonction = hurst_rs if method == "rs" else hurst_gph
    return lambda g: (float(fonction(g, **kw)), float("nan"))


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def estimate_hurst(
    x,
    method: str,
    input: str = "increments",
    *,
    ci: bool = True,
    ci_method: str = "auto",
    level: float = NIVEAU_DEFAUT,
    B: int = B_DEFAUT,
    block: int | None = None,
    seed: int | None = SEED_DEFAUT,
    M: int = 5,
    weighted: bool = False,
    center: bool = True,
    **kw,
) -> dict:
    """Estime H par la méthode choisie et renvoie dict(H, C, ci_low, ci_high, n).

    Paramètres
    ----------
    x : série 1D (incréments ou trajectoire selon ``input``)
    method : "cv1", "cv2", "cv3", "cv4", "rs" ou "gph"
    input : "increments" (rendements, variations de taux) ou "path" (log-vol, log-VIX)
    ci : calculer l'intervalle de confiance
    ci_method : "auto" (asymptotique pour cv1/cv2, bootstrap sinon), "bootstrap"
        ou "asymptotic" (cv1/cv2 seulement)
    level, B, block, seed : niveau, nombre de réplications, taille de bloc et
        graine du bootstrap (voir confidence.py)
    M, weighted : nombre de dilatations et pondération de cv3/cv4
    center : centrer les incréments avant la somme cumulée (input="increments")
    **kw : passés à l'estimateur sous-jacent (par exemple modified=True ou q=... pour
        "rs", power=... pour "gph")

    Retour
    ------
    dict(H, C, ci_low, ci_high, n). C est NaN sauf pour cv3 et cv4. n est le
    nombre d'observations utilisées (après retrait des NaN).
    """
    if method not in METHODS:
        raise ValueError(f"méthode inconnue : {method!r} (attendu : {list(METHODS)})")
    if input not in INPUTS:
        raise ValueError(f"input inconnu : {input!r} (attendu : {list(INPUTS)})")
    if ci_method not in ("auto", "bootstrap", "asymptotic"):
        raise ValueError(f"ci_method inconnu : {ci_method!r}")
    if ci_method == "asymptotic" and method not in ("cv1", "cv2"):
        raise ValueError("l'intervalle asymptotique n'existe que pour cv1 et cv2")

    x = _nettoyer(x, input)
    n = int(x.size)
    g = np.diff(x) if input == "path" else x
    x0 = float(x[0]) if input == "path" else 0.0

    if method in ("cv1", "cv2"):
        warnings.warn(
            f"{method} suppose C = 1 (trajectoire normalisée B(i/N)) : à réserver au fBm "
            "simulé ; sur des données de marché, utiliser cv3 ou cv4",
            UserWarning,
            stacklevel=2,
        )

    f = _estimateur(method, input, center, x0, M, weighted, kw)
    H, C = f(g)
    resultat = {"H": float(H), "C": float(C), "ci_low": float("nan"), "ci_high": float("nan"), "n": n}
    if not ci or not np.isfinite(H):
        return resultat

    utiliser_asymptotique = method in ("cv1", "cv2") and ci_method in ("auto", "asymptotic")
    if utiliser_asymptotique:
        # N = nombre de points de la trajectoire
        N = n + 1 if input == "increments" else n
        bas, haut = asymptotic_ci_known_scale(H, N, _FILTRE[method], level)
    else:
        with warnings.catch_warnings():
            # les warnings des réplications (domaine de a1...) sont déjà donnés pour H lui-même
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            bas, haut = bootstrap_ci(
                lambda gb: f(gb)[0], g, block=block, B=B, level=level, seed=seed
            )
    resultat["ci_low"], resultat["ci_high"] = bas, haut
    return resultat
