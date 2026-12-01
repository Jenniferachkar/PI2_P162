"""Estimateurs de H (et de C) par variations discrètes, Coeurjolly (2000, §4.5.2), k = 2.

Responsable : Mathias.

Convention : x est une trajectoire (le fBm lui-même, par ex. le log-prix),
x[i] = B(i/N), i = 0..N-1, avec E[(B(t) - B(s))^2] = C^2 |t - s|^(2H).

Pour un filtre a = (a_0, ..., a_l), la série filtrée est V(i/N) = sum_q a_q x[i - q]
et sa variance vaut C^2 pi_H^a(0), avec
    pi_H^a(0) = -1/2 N^(-2H) sum_{q,r} a_q a_r |q - r|^(2H).
Le filtre dilaté a^m (coefficients aux positions j*m) a pour variance
C^2 m^(2H) pi_H^a(0) : c'est ce qui permet d'estimer H sans connaître C.

Estimateurs :
- 1 (a1) et 2 (a2) : C = 1 connu, on résout S_N(a) = pi_H^a(0) ;
- 3 et 4 : C inconnu, régression de log S_N(a^m) sur log m (pente 2H), en
  moindres carrés ordinaires ou pondérés, pour a1 ou a2.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import brentq

# les deux filtres imposés par le tuteur
FILTERS: dict[str, np.ndarray] = {
    "a1": np.array([-1.0, 1.0]),
    "a2": np.array([-1.0, 2.0, -1.0]),
}

# au-delà de H = 3/4, l'estimateur par a1 n'a plus de limite gaussienne
SEUIL_A1 = 0.7
# bornes de recherche de H dans ]0, 1[
_H_MIN, _H_MAX = 1e-10, 1.0 - 1e-10
# troncature de la somme sur les retards pour les poids de l'estimateur pondéré
_TRONCATURE = 1000


def _filtre(filt: str) -> np.ndarray:
    """Coefficients du filtre nommé "a1" ou "a2"."""
    if filt not in FILTERS:
        raise ValueError(f"filtre inconnu : {filt!r} (attendu : {list(FILTERS)})")
    return FILTERS[filt]


def _trajectoire(x: np.ndarray) -> np.ndarray:
    """Vérifie que x est une trajectoire exploitable (1D, finie, non constante)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x doit être un tableau 1D, reçu {x.ndim} dimensions")
    if x.size < 2:
        raise ValueError("x doit contenir au moins 2 points")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contient des valeurs non finies (NaN ou inf)")
    if np.ptp(x) == 0:
        raise ValueError("série constante : H n'est pas défini")
    return x


def _dilate(a: np.ndarray, m: int) -> np.ndarray:
    """Filtre dilaté a^m : a_j placé en position j*m, zéros ailleurs."""
    am = np.zeros((len(a) - 1) * m + 1)
    am[::m] = a
    return am


def _exige_positif(s: float, x: np.ndarray) -> float:
    """Refuse un S_N nul aux arrondis près (par ex. droite parfaite filtrée par a2)."""
    seuil = (100 * np.finfo(float).eps * np.max(np.abs(x))) ** 2
    if not s > seuil:
        raise ValueError("S_N est nul : la série filtrée est constante égale à zéro")
    return s


def _pi_filtre(retards: np.ndarray, H: float, a: np.ndarray, m: int = 1) -> np.ndarray:
    """-1/2 sum_{q,r} a_q a_r |m(q - r) + i|^(2H) : covariance de a^m au retard i, sans N^(-2H)."""
    retards = np.asarray(retards, dtype=float)
    positions = np.arange(len(a))
    ecarts = m * np.subtract.outer(positions, positions).ravel()
    poids = np.outer(a, a).ravel()
    return -0.5 * np.sum(poids * np.abs(retards[..., None] + ecarts) ** (2 * H), axis=-1)


def s_n(x: np.ndarray, a: np.ndarray, m: int = 1) -> float:
    """Moyenne des carrés des variations filtrées par le filtre a dilaté d'un facteur m.

    Paramètres
    ----------
    x : trajectoire 1D de longueur N
    a : coefficients (a_0, ..., a_l) du filtre
    m : facteur de dilatation (entier >= 1)

    Retour
    ------
    S_N(a^m) = moyenne de V(i/N)^2 pour i = l*m..N-1, V(i/N) = sum_q a_q x[i - q*m]
    """
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    if int(m) != m or m < 1:
        raise ValueError(f"m doit être un entier >= 1, reçu {m}")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("x doit être un tableau 1D de valeurs finies")
    am = _dilate(a, int(m))
    if x.size < am.size:
        raise ValueError(f"N = {x.size} trop petit pour un filtre dilaté de longueur {am.size}")
    # convolve en mode "valid" calcule exactement sum_q a^m_q x[i - q]
    v = np.convolve(x, am, mode="valid")
    return float(np.mean(v**2))


def pi0(H: float, N: int, filt: str) -> float:
    """pi_H^a(0) = -1/2 N^(-2H) sum_{q,r} a_q a_r |q-r|^(2H) pour le filtre "a1" ou "a2".

    C'est la variance de la série filtrée pour C = 1. On a les formes fermées
    N^(-2H) pour a1 et N^(-2H) (4 - 2^(2H)) pour a2.
    """
    a = _filtre(filt)
    if not 0 < H < 1:
        raise ValueError(f"H doit être dans ]0, 1[, reçu H={H}")
    if N < 1:
        raise ValueError(f"N doit être >= 1, reçu N={N}")
    return float(N ** (-2.0 * H) * _pi_filtre(0.0, H, a))


def _avertir_domaine_a1(H: float, filt: str) -> None:
    """Prévient quand H estimé par a1 approche de la limite de validité 3/4."""
    if filt == "a1" and H > SEUIL_A1:
        warnings.warn(
            f"H estimé = {H:.3f} > {SEUIL_A1} avec le filtre a1 (valide pour H < 3/4) : "
            "préférer a2",
            RuntimeWarning,
            stacklevel=3,
        )


def estimate_H_known_scale(x: np.ndarray, filt: str = "a1") -> float:
    """Estimateurs 1 (filtre a1) et 2 (filtre a2) de H quand l'échelle est connue (C = 1).

    Attention : ces estimateurs n'ont de sens que si C = 1 avec le temps ramené
    sur [0, 1]. Ils ne s'appliquent pas à des données de marché brutes.

    Retour
    ------
    H estimé. Pour a1 la formule est explicite et peut sortir de ]0, 1[ si les
    hypothèses sont fausses. Pour a2, NaN (avec un warning) si l'équation n'a pas
    de solution dans ]0, 1[.
    """
    _filtre(filt)
    x = _trajectoire(x)
    N = x.size
    a = FILTERS[filt]
    s = _exige_positif(s_n(x, a), x)

    if filt == "a1":
        H = float(-np.log(s) / (2 * np.log(N)))
    else:
        def ecart(h: float) -> float:
            return pi0(h, N, filt) - s

        # pi0 décroît en H : une seule solution, s'il y a un changement de signe
        if ecart(_H_MIN) * ecart(_H_MAX) > 0:
            warnings.warn(
                f"pas de solution dans ]0, 1[ pour S_N = {s:.3e} et N = {N} : "
                "l'hypothèse C = 1 est probablement fausse",
                RuntimeWarning,
                stacklevel=2,
            )
            return float("nan")
        H = float(brentq(ecart, _H_MIN, _H_MAX, xtol=1e-12))

    _avertir_domaine_a1(H, filt)
    return H


def _poids(H: float, a: np.ndarray, M: int) -> np.ndarray:
    """Poids des dilatations m = 1..M : inverse de 2 sum_i rho^{a^m}(i)^2.

    2 sum_i rho^2 / N est la variance asymptotique de log S_N(a^m) : en moindres
    carrés pondérés, chaque point reçoit l'inverse de sa variance (le facteur
    1/N, commun à tous les points, ne change rien).
    """
    retards = np.arange(-_TRONCATURE, _TRONCATURE + 1, dtype=float)
    variances = np.empty(M)
    for m in range(1, M + 1):
        pi = _pi_filtre(retards, H, a, m)
        rho = pi / pi[_TRONCATURE]  # indice central = retard 0
        variances[m - 1] = 2 * np.sum(rho**2)
    return 1.0 / variances


def _regression(u: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Droite y = theta + pente * u par moindres carrés pondérés : (pente, theta)."""
    u_moy = np.average(u, weights=w)
    y_moy = np.average(y, weights=w)
    pente = np.sum(w * (u - u_moy) * (y - y_moy)) / np.sum(w * (u - u_moy) ** 2)
    return float(pente), float(y_moy - pente * u_moy)


def estimate_H_C(
    x: np.ndarray, filt: str = "a1", M: int = 5, weighted: bool = False
) -> tuple[float, float]:
    """Estimateurs 3 et 4 : (H, C) par régression de log S_N(a^m) sur log m, m = 1..M.

    Comme S_N(a^m) approche C^2 m^(2H) N^(-2H) pi(H), avec pi = 1 pour a1 et
    4 - 2^(2H) pour a2, la droite a pour pente 2H et pour ordonnée à l'origine
    theta = log(C^2 N^(-2H) pi(H)), d'où C = N^H exp(theta/2) / sqrt(pi(H)).

    Paramètres
    ----------
    x : trajectoire 1D
    filt : "a1" (estimateur 3) ou "a2" (estimateur 4)
    M : nombre de dilatations (>= 2)
    weighted : moindres carrés pondérés par l'inverse de la variance asymptotique,
        calculée au H donné par la régression non pondérée

    Retour
    ------
    (H, C). C vaut NaN (avec un warning) si H estimé sort de ]0, 1[.
    """
    a = _filtre(filt)
    if int(M) != M or M < 2:
        raise ValueError(f"M doit être un entier >= 2, reçu {M}")
    M = int(M)
    x = _trajectoire(x)
    N = x.size
    longueur_max = (len(a) - 1) * M + 1
    if N <= longueur_max:
        raise ValueError(f"N = {N} trop petit pour M = {M} avec le filtre {filt}")

    log_m = np.log(np.arange(1, M + 1))
    log_s = np.log([_exige_positif(s_n(x, a, m), x) for m in range(1, M + 1)])
    pente, theta = _regression(log_m, log_s, np.ones(M))
    if weighted:
        H_pilote = float(np.clip(pente / 2, 0.01, 0.99))
        pente, theta = _regression(log_m, log_s, _poids(H_pilote, a, M))

    H = pente / 2
    _avertir_domaine_a1(H, filt)
    if not 0 < H < 1:
        warnings.warn(
            f"H estimé = {H:.3f} hors de ]0, 1[ : C n'est pas défini",
            RuntimeWarning,
            stacklevel=2,
        )
        return float(H), float("nan")
    # pi0(H, 1, filt) = pi(H) sans le facteur N^(-2H)
    C = N**H * np.exp(theta / 2) / np.sqrt(pi0(H, 1, filt))
    return float(H), float(C)
