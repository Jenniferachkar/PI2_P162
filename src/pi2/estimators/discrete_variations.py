"""Estimateurs de H (et de C) par variations discrètes, Coeurjolly (2000, §4.5.2), k = 2.

Responsable : Mathias.
STUB créé par Jennifer pour le squelette du dépôt : les noms et signatures
suivent le contrat d'interface, Mathias remplace les corps des fonctions.

Convention : x est une trajectoire (le fBm lui-même, par ex. le log-prix),
x[i] = B(i/N), i = 0..N-1.
"""

from __future__ import annotations

import numpy as np

# les deux filtres imposés par le tuteur (c'est juste une constante, donc déjà rempli)
FILTERS: dict[str, np.ndarray] = {
    "a1": np.array([-1.0, 1.0]),
    "a2": np.array([-1.0, 2.0, -1.0]),
}


def s_n(x: np.ndarray, a: np.ndarray, m: int = 1) -> float:
    """Moyenne des carrés des variations filtrées par le filtre a dilaté d'un facteur m."""
    raise NotImplementedError("s_n : à implémenter par Mathias")


def pi0(H: float, N: int, filt: str) -> float:
    """pi_H^a(0) = -1/2 N^(-2H) sum_{q,r} a_q a_r |q-r|^(2H) pour le filtre "a1" ou "a2"."""
    raise NotImplementedError("pi0 : à implémenter par Mathias")


def estimate_H_known_scale(x: np.ndarray, filt: str = "a1") -> float:
    """Estimateurs 1 (filtre a1) et 2 (filtre a2) de H quand l'échelle est connue (C = 1)."""
    raise NotImplementedError("estimate_H_known_scale : à implémenter par Mathias")


def estimate_H_C(
    x: np.ndarray, filt: str = "a1", M: int = 5, weighted: bool = False
) -> tuple[float, float]:
    """Estimateurs 3 et 4 : (H, C) par régression de log S_N(a^m) sur log m, m = 1..M."""
    raise NotImplementedError("estimate_H_C : à implémenter par Mathias")
