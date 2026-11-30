"""Autres estimateurs de Hurst pour comparaison : R/S (classique et Lo), GPH, DFA.

Responsable : Rayan.
STUB créé par Jennifer pour le squelette du dépôt.
Attention : ici l'entrée ce sont les INCRÉMENTS (les rendements), pas la trajectoire.
"""

from __future__ import annotations

import numpy as np


def hurst_rs(increments: np.ndarray, modified: bool = False, q: int | None = None) -> float:
    """Statistique R/S de Mandelbrot (ou version modifiée de Lo 1991 si modified=True)."""
    raise NotImplementedError("hurst_rs : à implémenter par Rayan")


def hurst_gph(increments: np.ndarray, power: float = 0.5) -> float:
    """Estimateur de Geweke et Porter-Hudak (périodogramme), H = d + 1/2."""
    raise NotImplementedError("hurst_gph : à implémenter par Rayan")


def hurst_dfa(increments: np.ndarray) -> float:
    """Detrended fluctuation analysis d'ordre 1."""
    raise NotImplementedError("hurst_dfa : à implémenter par Rayan")
