"""H sur fenêtre glissante, et test de stabilité de H dans le temps.

Responsable : Alexis.

``rolling_hurst`` applique ``estimate_hurst`` à chaque fenêtre. Pour savoir si les
variations de H(t) sont plus que du bruit d'estimation, ``test_stabilite`` compare leur
dispersion à celle obtenue quand H est constant : on tire au sort le SIGNE de chaque
rendement en gardant |r|. La série obtenue a les mêmes queues lourdes et les mêmes
périodes agitées que l'actif, mais aucune corrélation : H = 0,5 partout.

Lecture des séries de volatilité
--------------------------------
La vol réalisée sur 21 jours est une moyenne glissante : d'un jour à l'autre un seul r²
entre et un seul sort. Aux échelles 1 à 5 jours vues par cv3 et cv4, elle ressemble donc à
une marche aléatoire (H proche de 0,5) QUEL QUE SOIT l'actif. ``bande_permutation`` donne la
valeur obtenue quand on mélange les jours (plus aucune mémoire) : un H dans cette bande
ne dit rien sur l'actif.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd

from pi2.estimators.api import estimate_hurst

COLONNES = ["start", "end", "H", "ci_low", "ci_high", "n"]


def _fenetres(n: int, window: int, step: int) -> range:
    if window < 100:
        raise ValueError("window doit être >= 100 (minimum de estimate_hurst)")
    if step < 1:
        raise ValueError("step doit être >= 1")
    if n < window:
        raise ValueError(f"série trop courte ({n} points) pour une fenêtre de {window}")
    return range(0, n - window + 1, step)


def rolling_hurst(
    x: pd.Series | np.ndarray,
    method: str = "cv4",
    window: int = 500,
    step: int = 20,
    input: str = "increments",
    **kw,
) -> pd.DataFrame:
    """H et IC sur fenêtres glissantes ; une ligne par fenêtre, colonnes COLONNES.

    x : série (index de dates conservé dans start / end). Les NaN sont retirés.
    window, step : longueur et décalage des fenêtres, en observations.
    input, **kw : passés à estimate_hurst (ci, B, M...).
    La valeur d'une fenêtre décrit toute la période start -> end, pas la seule date end.
    Une fenêtre où l'estimation échoue donne H = NaN.
    """
    s = pd.Series(x, dtype=float).dropna()
    v, idx = s.to_numpy(), s.index
    lignes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # domaine de a1, C = 1 : répétés à chaque fenêtre
        for i in _fenetres(len(v), window, step):
            try:
                e = estimate_hurst(v[i : i + window], method, input=input, **kw)
            except ArithmeticError:
                e = dict(H=np.nan, ci_low=np.nan, ci_high=np.nan, n=window)
            lignes.append({"start": idx[i], "end": idx[i + window - 1],
                           **{c: e[c] for c in ("H", "ci_low", "ci_high", "n")}})
    return pd.DataFrame(lignes, columns=COLONNES)


def test_stabilite(
    r: pd.Series | np.ndarray,
    method: str = "cv4",
    window: int = 500,
    step: int = 20,
    n_sim: int = 200,
    seed: int = 0,
) -> dict:
    """H(t) des rendements varie-t-il plus que si H était constant ?

    Statistique : écart-type de H entre fenêtres. Référence : la même statistique sur
    n_sim séries à signes tirés au sort. Renvoie dict(std, std_ref, std_ref_q95, p_value).
    La référence a H = 0,5 : le test convient à des rendements (H proche de 0,5), pas à |r|.
    """
    v = pd.Series(r, dtype=float).dropna().to_numpy()

    def dispersion(y: np.ndarray) -> float:
        return float(rolling_hurst(y, method, window, step, ci=False)["H"].std(ddof=1))

    rng = np.random.default_rng(seed)
    obs = dispersion(v)
    ref = np.array([dispersion(v * rng.choice([-1.0, 1.0], v.size)) for _ in range(n_sim)])
    return {"std": obs, "std_ref": float(ref.mean()), "std_ref_q95": float(np.quantile(ref, 0.95)),
            "p_value": float((1 + np.sum(ref >= obs)) / (n_sim + 1))}


test_stabilite.__test__ = False  # ce n'est pas un test pytest


def bande_permutation(
    r: pd.Series,
    transformation: Callable[[pd.Series], pd.Series],
    method: str = "cv4",
    input: str = "increments",
    n_sim: int = 200,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(q2,5 ; moyenne ; q97,5) de H(transformation(r)) quand on mélange les jours de r."""
    r = pd.Series(r, dtype=float).dropna()
    rng = np.random.default_rng(seed)
    h = [estimate_hurst(transformation(pd.Series(rng.permutation(r.to_numpy()), index=r.index)).to_numpy(),
                        method, input=input, ci=False)["H"] for _ in range(n_sim)]
    bas, haut = np.quantile(h, [0.025, 0.975])
    return float(bas), float(np.mean(h)), float(haut)
