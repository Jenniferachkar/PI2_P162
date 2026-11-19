"""Validation Monte Carlo des estimateurs (biais, écart-type, RMSE).

Responsable : Alexis.
STUB créé par Jennifer pour le squelette du dépôt.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd


def monte_carlo(
    estimator_fn: Callable, H_list, N_list, n_rep: int, seed: int = 0
) -> pd.DataFrame:
    """Lance n_rep simulations pour chaque (H, N) et résume l'estimateur.

    Colonnes du résultat : H_true, N, mean, bias, std, rmse, asym_std
    """
    raise NotImplementedError("monte_carlo : à implémenter par Alexis")
