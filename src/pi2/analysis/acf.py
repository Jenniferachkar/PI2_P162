"""ACF, PACF, bandes de confiance, test de Ljung-Box et figures.

Responsable : Ilyasse.
STUB créé par Jennifer pour le squelette du dépôt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    """Autocorrélations empiriques de x pour les lags 0..nlags."""
    raise NotImplementedError("acf : à implémenter par Ilyasse")


def pacf(x: np.ndarray, nlags: int) -> np.ndarray:
    """Autocorrélations partielles de x pour les lags 0..nlags."""
    raise NotImplementedError("pacf : à implémenter par Ilyasse")


def confidence_band(n: int, alpha: float = 0.05) -> float:
    """Demi-largeur de la bande de Bartlett +/- z_(1-alpha/2) / sqrt(n)."""
    raise NotImplementedError("confidence_band : à implémenter par Ilyasse")


def ljung_box(x: np.ndarray, lags) -> pd.DataFrame:
    """Test de Ljung-Box : statistique et p-value pour chaque lag demandé."""
    raise NotImplementedError("ljung_box : à implémenter par Ilyasse")


def plot_acf_pacf(x: np.ndarray, nlags: int, title: str):
    """Figure matplotlib avec l'ACF et la PACF et leurs bandes de confiance."""
    raise NotImplementedError("plot_acf_pacf : à implémenter par Ilyasse")
