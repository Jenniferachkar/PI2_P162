"""Simulation du fBm par la méthode de Wood-Chan (plongement circulant + FFT).

Responsable : Alexis.
STUB créé par Jennifer pour le squelette du dépôt : la signature respecte le
contrat d'interface, Alexis remplace le corps de la fonction.
"""

from __future__ import annotations

import numpy as np


def simulate_fbm(n: int, H: float, C: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Simule une trajectoire de fBm B(i/n), i = 0..n-1, avec B(0) = 0.

    Paramètres
    ----------
    n : nombre de points de la grille i/n sur [0, 1]
    H : paramètre de Hurst, 0 < H < 1
    C : paramètre d'échelle, E[(B(t)-B(s))^2] = C^2 |t-s|^(2H)
    seed : graine aléatoire (pour que les résultats soient reproductibles)

    Retour
    ------
    np.ndarray 1D de longueur n
    """
    # TODO (Alexis) : méthode de Wood-Chan
    raise NotImplementedError("simulate_fbm : à implémenter par Alexis")
