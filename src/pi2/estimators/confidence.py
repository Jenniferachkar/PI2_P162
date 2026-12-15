"""Intervalles de confiance pour les estimateurs de H.

Responsable : Mathias.

Deux méthodes
-------------
1. Bootstrap par blocs mobiles (moving block bootstrap, Künsch 1989) sur les
   INCRÉMENTS. On tire au hasard des blocs de ``block`` incréments consécutifs,
   on les recolle, on recalcule l'estimateur, et on prend les quantiles de H.
   Valable pour les six méthodes, mais les blocs coupent la dépendance au-delà
   de leur longueur : pour R/S et GPH (qui mesurent justement la mémoire
   longue) l'intervalle est donc trop étroit et décalé vers 0,5. Pour les
   estimateurs de Coeurjolly, qui ne regardent que les échelles 1..M, le
   bootstrap est bien adapté.
2. Intervalle asymptotique, seulement pour les estimateurs 1 et 2 (C = 1 connu).
   Coeurjolly (2000, §4.5.2) : sqrt(N) log N (H_hat - H) -> N(0, sigma^2), donc
   H_hat +- z * asym_std(H_hat, N, filtre). On réutilise ``asym_std`` d'Alexis
   (avec la correction N fini pour a2). Vérifié par simulation : voir
   reports/contrib/mathias_janvier.md. Cet intervalle suppose C = 1 : il n'a
   aucun sens sur des données de marché.

Les fonctions ne dépendent pas de l'estimateur : on leur passe un appelable
``estimateur(increments) -> H``.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.stats import norm

from pi2.analysis.montecarlo import asym_std

B_DEFAUT = 500
SEED_DEFAUT = 0
NIVEAU_DEFAUT = 0.95
# part minimale de réplications valides pour qu'on accepte de donner un intervalle
PART_VALIDE_MIN = 0.5


def taille_bloc_defaut(n: int) -> int:
    """Taille de bloc par défaut : racine carrée de n (au moins 5, au plus n // 2).

    Règle empirique usuelle (n^(1/2) pour des données dépendantes). Pour une
    mémoire longue, un bloc plus grand garde plus de dépendance mais donne
    moins de blocs distincts : à régler avec le paramètre ``block``.
    """
    return int(min(max(round(np.sqrt(n)), 5), max(n // 2, 1)))


def moving_block_resample(
    increments: np.ndarray, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Un rééchantillon par blocs mobiles, de même longueur que ``increments``.

    Les blocs sont les fenêtres de ``block`` valeurs consécutives (n - block + 1
    blocs possibles, se chevauchant), tirées avec remise puis recollées et
    tronquées à n valeurs.
    """
    g = np.asarray(increments, dtype=float)
    n = g.size
    if not 1 <= block <= n:
        raise ValueError(f"block doit être entre 1 et n = {n}, reçu {block}")
    nb = -(-n // block)  # division entière par excès
    debuts = rng.integers(0, n - block + 1, size=nb)
    indices = (debuts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return g[indices]


def bootstrap_ci(
    estimateur: Callable[[np.ndarray], float],
    increments: np.ndarray,
    *,
    block: int | None = None,
    B: int = B_DEFAUT,
    level: float = NIVEAU_DEFAUT,
    seed: int | None = SEED_DEFAUT,
) -> tuple[float, float]:
    """Intervalle de confiance bootstrap par blocs mobiles (percentiles).

    Paramètres
    ----------
    estimateur : fonction (incréments) -> H. Elle peut lever ValueError ou
        renvoyer NaN : la réplication est alors écartée.
    increments : incréments observés (1D, finis)
    block : taille de bloc (défaut : ``taille_bloc_defaut``)
    B : nombre de réplications (500 par défaut)
    level : niveau de confiance (0,95 par défaut)
    seed : graine fixe, pour que le résultat soit reproductible

    Retour
    ------
    (ci_low, ci_high). (NaN, NaN) avec un warning si moins de la moitié des
    réplications donnent une estimation valide.
    """
    if not 0 < level < 1:
        raise ValueError(f"level doit être dans ]0, 1[, reçu {level}")
    if int(B) != B or B < 2:
        raise ValueError(f"B doit être un entier >= 2, reçu {B}")
    g = np.asarray(increments, dtype=float)
    b = taille_bloc_defaut(g.size) if block is None else int(block)
    rng = np.random.default_rng(seed)

    valeurs = []
    for _ in range(int(B)):
        try:
            h = estimateur(moving_block_resample(g, b, rng))
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(h):
            valeurs.append(h)
    if len(valeurs) < PART_VALIDE_MIN * B:
        warnings.warn(
            f"bootstrap : seulement {len(valeurs)} réplications valides sur {B}, "
            "intervalle non calculé",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan"), float("nan")
    alpha = 1.0 - level
    bas, haut = np.quantile(valeurs, [alpha / 2, 1 - alpha / 2])
    return float(bas), float(haut)


def asymptotic_ci_known_scale(
    H: float, N: int, filt: str, level: float = NIVEAU_DEFAUT
) -> tuple[float, float]:
    """Intervalle asymptotique de l'estimateur 1 (a1) ou 2 (a2), C = 1 connu.

    H +- z_{(1+level)/2} * asym_std(H, N, filtre), avec la correction N fini
    (dérivée de pi(0) pour a2). H est ramené dans [0,01 ; 0,99] pour calculer
    l'écart-type. Pour a1, le résultat n'est valable que pour H < 3/4.
    """
    if not 0 < level < 1:
        raise ValueError(f"level doit être dans ]0, 1[, reçu {level}")
    if not np.isfinite(H):
        return float("nan"), float("nan")
    h = float(np.clip(H, 0.01, 0.99))
    s = asym_std(h, int(N), filt, correction_n_fini=True)
    z = float(norm.ppf(0.5 + level / 2))
    return float(H - z * s), float(H + z * s)
