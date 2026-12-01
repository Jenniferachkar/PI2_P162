"""Simulation exacte du mouvement brownien fractionnaire (fBm) par la méthode de Wood-Chan.

Responsable : Alexis.

Principe (Wood et Chan, 1994 ; Coeurjolly, 2000, §3) :

1. Le bruit gaussien fractionnaire (fGn) de pas 1, G_k = B_H(k+1) - B_H(k), est
   stationnaire de covariance
       gamma(k) = 1/2 (|k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H)).
2. Sa matrice de covariance (Toeplitz, taille n-1) est plongée dans une matrice
   circulante de taille 2m (m puissance de 2, m >= n-1), dont la première ligne
   est (gamma(0), ..., gamma(m), gamma(m-1), ..., gamma(1)).
3. Une matrice circulante est diagonalisée par la transformée de Fourier : ses
   valeurs propres sont la FFT de sa première ligne. Si elles sont toutes >= 0,
   on obtient un vecteur gaussien de covariance exacte en multipliant un bruit
   complexe par la racine des valeurs propres puis en refaisant une FFT.
4. Par autosimilarité, les incréments sur la grille i/n valent n^(-H) G_k ;
   on multiplie par C, on fait la somme cumulée et on ajoute B(0) = 0.

La simulation est exacte (pas d'approximation) et coûte O(n log n).
"""

from __future__ import annotations

import numpy as np

# en dessous de ce seuil, une valeur propre négative est un simple arrondi numérique
_TOLERANCE_VP = 1e-10
# on double la taille du plongement au plus ce nombre de fois avant d'abandonner
_MAX_DOUBLEMENTS = 8


def autocovariance_fgn(k: np.ndarray, H: float) -> np.ndarray:
    """Autocovariance gamma(k) du bruit gaussien fractionnaire de pas 1 (variance 1)."""
    k = np.abs(np.asarray(k, dtype=float))
    return 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def valeurs_propres_circulantes(n_inc: int, H: float, m: int | None = None) -> np.ndarray:
    """Valeurs propres de la matrice circulante de taille 2m qui plonge la covariance du fGn.

    Paramètres
    ----------
    n_inc : nombre d'incréments à simuler (taille de la matrice de Toeplitz)
    H : paramètre de Hurst
    m : demi-taille du plongement ; par défaut la plus petite puissance de 2 >= n_inc

    Retour
    ------
    np.ndarray réel de longueur 2m (FFT de la première ligne de la circulante)
    """
    if m is None:
        m = 1 << max(int(np.ceil(np.log2(max(n_inc, 1)))), 0)
    gamma = autocovariance_fgn(np.arange(m + 1), H)
    premiere_ligne = np.concatenate([gamma, gamma[-2:0:-1]])  # longueur 2m
    # la première ligne est symétrique, donc la FFT est réelle (on retire l'arrondi imaginaire)
    return np.fft.fft(premiere_ligne).real


def simulate_fgn(n_inc: int, H: float, rng: np.random.Generator) -> np.ndarray:
    """Simule n_inc valeurs du bruit gaussien fractionnaire de pas 1 (Wood-Chan).

    Lève ValueError si aucune taille de plongement raisonnable ne donne une
    matrice circulante semi-définie positive.
    """
    if n_inc <= 0:
        return np.empty(0)
    m = 1 << max(int(np.ceil(np.log2(n_inc))), 0)
    for _ in range(_MAX_DOUBLEMENTS + 1):
        vp = valeurs_propres_circulantes(n_inc, H, m)
        if vp.min() >= -_TOLERANCE_VP * vp.max():
            break
        m *= 2  # Wood et Chan : agrandir le plongement rend souvent la matrice positive
    else:
        raise ValueError(
            f"Wood-Chan : la matrice circulante a une valeur propre négative "
            f"({vp.min():.3e}) pour H={H}, n={n_inc} même avec 2m={2 * m} ; "
            "la simulation exacte n'est pas possible."
        )
    vp = np.clip(vp, 0.0, None)  # on retire les -1e-16 dus aux arrondis
    taille = 2 * m
    # W = Q diag(sqrt(lambda)) Q* Z, avec Z ~ N(0, I) complexe : partie réelle de covariance exacte
    z = rng.standard_normal(taille) + 1j * rng.standard_normal(taille)
    w = np.fft.fft(np.sqrt(vp / taille) * z)
    return w.real[:n_inc]


def simulate_fbm(n: int, H: float, C: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Simule une trajectoire de fBm B(i/n), i = 0..n-1, avec B(0) = 0 (méthode de Wood-Chan).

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
    if not 0 < H < 1:
        raise ValueError(f"H doit être dans ]0, 1[, reçu H={H}")
    if n < 1:
        raise ValueError(f"n doit être >= 1, reçu n={n}")
    if C <= 0:
        raise ValueError(f"C doit être > 0, reçu C={C}")
    rng = np.random.default_rng(seed)
    increments = C * n ** (-H) * simulate_fgn(n - 1, H, rng)
    return np.concatenate([[0.0], np.cumsum(increments)])
