"""Validation Monte Carlo des estimateurs de H (biais, écart-type, RMSE) et variance asymptotique.

Responsable : Alexis.

Deux parties :

1. ``monte_carlo`` : pour chaque couple (H, N), simule n_rep trajectoires de fBm
   (Wood-Chan, ``pi2.fbm.simulation``), applique l'estimateur et résume les
   estimations (moyenne, biais, écart-type, RMSE).
2. La variance asymptotique des estimateurs 1 et 2 de Coeurjolly (2000, §4.5.2) :
       sqrt(N) log N (H_hat - H)  ->  N(0, sigma^2),
       sigma^2 = 1/2 sum_{i in Z} rho(i)^2,   rho(i) = pi^a(i) / pi^a(0),
       pi^a(i) proportionnel à -1/2 sum_{q,r} a_q a_r |q - r + i|^(2H).
   Le facteur C^2 N^(-2H) de pi^a se simplifie dans rho : rho ne dépend que de H et du filtre.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from pi2.estimators.discrete_variations import FILTERS
from pi2.fbm.simulation import simulate_fbm

COLONNES = ["H_true", "N", "mean", "bias", "std", "rmse", "asym_std"]

# troncature par défaut de la somme sur i (voir sigma2_asymptotique)
TRONCATURE = 1000


# ---------------------------------------------------------------------------
# variance asymptotique
# ---------------------------------------------------------------------------

def _filtre(filt: str | Sequence[float]) -> np.ndarray:
    """Renvoie le filtre sous forme de tableau (accepte "a1", "a2" ou des coefficients)."""
    if isinstance(filt, str):
        if filt not in FILTERS:
            raise ValueError(f"filtre inconnu : {filt!r} (attendu : {list(FILTERS)})")
        return np.asarray(FILTERS[filt], dtype=float)
    return np.asarray(filt, dtype=float)


def ordre_filtre(a: np.ndarray) -> int:
    """Ordre p du filtre : nombre de moments nuls (sum a_q q^j = 0 pour j < p)."""
    q = np.arange(len(a), dtype=float)
    p = 0
    while p < len(a) and abs(np.sum(a * q**p)) < 1e-12:
        p += 1
    return p


def pi_filtre(i: np.ndarray | float, H: float, filt: str | Sequence[float] = "a1") -> np.ndarray:
    """pi^a(i) = -1/2 sum_{q,r} a_q a_r |q - r + i|^(2H), sans le facteur C^2 N^(-2H).

    C'est la covariance (à ce facteur près) entre V^a(j) et V^a(j+i), où V^a est
    la série filtrée de la trajectoire.
    """
    a = _filtre(filt)
    i = np.asarray(i, dtype=float)
    ecarts = np.subtract.outer(np.arange(len(a)), np.arange(len(a))).ravel()
    poids = np.outer(a, a).ravel()
    return -0.5 * np.sum(poids * np.abs(i[..., None] + ecarts) ** (2 * H), axis=-1)


def rho_filtre(i: np.ndarray | float, H: float, filt: str | Sequence[float] = "a1") -> np.ndarray:
    """Corrélation rho(i) = pi^a(i) / pi^a(0) de la série filtrée."""
    return pi_filtre(i, H, filt) / pi_filtre(0.0, H, filt)


def sigma2_asymptotique(
    H: float,
    filt: str | Sequence[float] = "a1",
    L: int = TRONCATURE,
    correction_queue: bool = False,
) -> float:
    """sigma^2 = 1/2 sum_{|i| <= L} rho(i)^2 (variance asymptotique des estimateurs 1 et 2).

    Choix de la troncature L = 1000 : pour un filtre d'ordre p, rho(i) décroît
    comme |i|^(2H - 2p). Les termes négligés valent donc environ
    rho(L)^2 L / (4p - 4H - 1) :
    - pour a2 (p = 2), rho(i)^2 ~ i^(4H-8) et le reste est < 1e-9 dès L = 1000 :
      la troncature est sans effet ;
    - pour a1 (p = 1) et H <= 1/2, le reste est < 1e-6 ;
    - pour a1 et 1/2 < H < 3/4, la série converge très lentement (reste en
      L^(4H-3)) : à H = 0,7 on obtient 0,866 avec L = 1000 contre 0,964 à la
      limite. ``correction_queue=True`` ajoute ce reste (approximation intégrale) ;
    - pour a1 et H >= 3/4 la série diverge : la normalisation sqrt(N) log N n'est
      plus la bonne et on renvoie +inf.

    Paramètres
    ----------
    H : paramètre de Hurst
    filt : "a1", "a2" ou coefficients du filtre
    L : troncature de la somme
    correction_queue : ajoute l'estimation du reste sum_{|i| > L} rho(i)^2
    """
    a = _filtre(filt)
    p = ordre_filtre(a)
    if 4 * p - 4 * H - 1 <= 0:
        return float("inf")
    i = np.arange(-L, L + 1, dtype=float)
    r = rho_filtre(i, H, a)
    somme = float(np.sum(r**2))
    if correction_queue:
        # sum_{i > L} rho(L)^2 (i/L)^(4H - 4p) ≈ rho(L)^2 L / (4p - 4H - 1), des deux côtés
        somme += 2.0 * r[-1] ** 2 * L / (4 * p - 4 * H - 1)
    return 0.5 * somme


def asym_std(
    H: float, N: int, filt: str | Sequence[float] = "a1", L: int = TRONCATURE,
    correction_queue: bool = False, correction_n_fini: bool = False,
) -> float:
    """Écart-type asymptotique sigma / (sqrt(N) log N) des estimateurs 1 (a1) et 2 (a2).

    correction_n_fini=True : méthode delta sans négliger la dérivée de pi^a_H(0).
    L'estimateur résout log S_N = log c(H) - 2H log N avec c(H) = pi^a_H(0) ; la
    pente exacte en H est 2 log N - c'(H)/c(H), et non 2 log N. Pour a1, c = 1 et
    rien ne change ; pour a2, c(H) = 4 - 4^H et la correction réduit l'écart-type
    de 5 % (H = 0,1) à 25 % (H = 0,8) quand N = 500. Elle disparaît quand N -> infini.
    """
    s2 = sigma2_asymptotique(H, filt, L, correction_queue)
    pente = 2 * np.log(N)
    if correction_n_fini:
        h = 1e-5
        dlog_c = (np.log(pi_filtre(0.0, H + h, filt)) - np.log(pi_filtre(0.0, H - h, filt))) / (2 * h)
        pente = pente - dlog_c
    return float(2 * np.sqrt(s2) / (np.sqrt(N) * abs(pente)))


def asym_std_fn(filt: str, **kwargs) -> Callable[[float, int], float]:
    """Fonction (H, N) -> écart-type asymptotique, à passer à ``monte_carlo``."""
    return lambda H, N: asym_std(H, N, filt, **kwargs)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

def _premier_element(valeur) -> float:
    """L'estimateur peut renvoyer H ou (H, C) : on garde H."""
    if isinstance(valeur, (tuple, list, np.ndarray)) and np.ndim(valeur) > 0:
        valeur = valeur[0]
    return float(valeur)


def simulate_estimates(
    estimator_fn: Callable,
    H_list,
    N_list,
    n_rep: int,
    seed: int = 0,
    C: float = 1.0,
    simulator: Callable[..., np.ndarray] = simulate_fbm,
) -> dict[tuple[float, int], np.ndarray]:
    """Estimations brutes : dict (H, N) -> tableau des n_rep estimations de H.

    Chaque (H, N) reçoit des graines dérivées de (seed, H, N) par SeedSequence :
    le résultat est reproductible, ne dépend pas de l'ordre des listes, et deux
    estimateurs lancés avec la même graine voient exactement les mêmes trajectoires.
    Une estimation qui lève ValueError / ArithmeticError ou qui n'est pas finie
    vaut NaN. NotImplementedError (stub d'un collègue) n'est pas interceptée.
    """
    if n_rep < 1:
        raise ValueError("n_rep doit être >= 1")
    brutes: dict[tuple[float, int], np.ndarray] = {}
    for H in H_list:
        for N in N_list:
            ss = np.random.SeedSequence([seed, int(round(float(H) * 1e6)), int(N)])
            estimations = np.full(n_rep, np.nan)
            for k, g in enumerate(ss.generate_state(n_rep)):
                x = simulator(int(N), float(H), C, int(g))
                try:
                    estimations[k] = _premier_element(estimator_fn(x))
                except (ValueError, ArithmeticError):
                    pass
            brutes[(float(H), int(N))] = estimations
    return brutes


def summarize(
    estimates: dict[tuple[float, int], np.ndarray],
    asym_std_fn: Callable[[float, int], float] | None = None,
) -> pd.DataFrame:
    """Résume les estimations brutes : une ligne par (H, N), colonnes COLONNES + n_ok."""
    lignes = []
    for (H, N), est in estimates.items():
        ok = est[np.isfinite(est)]
        lignes.append({
            "H_true": H,
            "N": N,
            "mean": ok.mean() if ok.size else np.nan,
            "bias": ok.mean() - H if ok.size else np.nan,
            "std": ok.std(ddof=1) if ok.size > 1 else np.nan,
            "rmse": np.sqrt(np.mean((ok - H) ** 2)) if ok.size else np.nan,
            "asym_std": asym_std_fn(H, N) if asym_std_fn else np.nan,
            "n_ok": int(ok.size),
        })
    return pd.DataFrame(lignes, columns=COLONNES + ["n_ok"])


def monte_carlo(
    estimator_fn: Callable,
    H_list,
    N_list,
    n_rep: int,
    seed: int = 0,
    asym_std_fn: Callable[[float, int], float] | None = None,
    C: float = 1.0,
    simulator: Callable[..., np.ndarray] = simulate_fbm,
) -> pd.DataFrame:
    """Lance n_rep simulations pour chaque (H, N) et résume l'estimateur.

    Paramètres
    ----------
    estimator_fn : callable trajectoire x -> H (float) ou -> (H, C) ; x[i] = B(i/N)
    H_list, N_list : valeurs de H et de N à tester
    n_rep : nombre de répétitions par couple (H, N)
    seed : graine globale (voir simulate_estimates)
    asym_std_fn : (H, N) -> écart-type asymptotique théorique ; NaN si absent
    C : échelle du fBm simulé (C = 1 pour les estimateurs 1 et 2)
    simulator : simulateur (n, H, C, seed) -> trajectoire, Wood-Chan par défaut

    Retour
    ------
    DataFrame, une ligne par (H, N), colonnes H_true, N, mean, bias, std, rmse,
    asym_std, puis n_ok (nombre d'estimations finies, les autres sont ignorées).
    Pour les estimations brutes (histogrammes), utiliser simulate_estimates.
    """
    brutes = simulate_estimates(estimator_fn, H_list, N_list, n_rep, seed, C, simulator)
    return summarize(brutes, asym_std_fn)
