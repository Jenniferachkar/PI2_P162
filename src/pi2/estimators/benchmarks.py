"""Autres estimateurs de Hurst pour comparaison : R/S (classique et Lo), GPH, DFA.

Responsable : Rayan.
Attention : ici l'entrée ce sont les INCRÉMENTS (les rendements), pas la trajectoire.
Pour une trajectoire x, on passe donc np.diff(x).

Biais connus (à garder en tête pour lire les résultats)
-------------------------------------------------------
R/S classique : biaisé sur les petits échantillons (H surestimé pour du bruit
    blanc ou une série anti-persistante, sous-estimé quand H est proche de 1) ;
    sensible à la dépendance de court terme (un AR(1) donne H > 0,5).
R/S de Lo : corrige la dépendance de court terme, mais le choix de q est délicat.
    Un q grand absorbe aussi une partie de la mémoire longue : avec le q par
    défaut, un fBm de H = 0,8 donne environ 0,6. Pour conclure sur la mémoire
    longue, utiliser le test lo_statistic plutôt que ce H.
GPH : presque sans hypothèse sur le court terme, mais variance élevée (seulement
    m = N^power fréquences). power grand : moins de variance, plus de biais.
    Sur le bruit gaussien fractionnaire, la forme (4 sin²(λ/2))^(-d) n'est
    qu'approchée, d'où un petit biais.
DFA : robuste aux tendances lentes, mais les petites boîtes biaisent la pente et
    les grandes boîtes sont peu nombreuses, donc bruitées.
"""

from __future__ import annotations

import numpy as np

# longueur minimale : il faut au moins quelques tailles de blocs entre 10 et N/4
LONGUEUR_MIN = 100
TAILLE_BLOC_MIN = 10
NB_TAILLES = 20

# intervalle d'acceptation à 95 % de la statistique V de Lo (1991) sous
# l'hypothèse "pas de mémoire longue"
LO_BORNES_95 = (0.809, 1.862)


# ---------------------------------------------------------------------------
# fonctions internes
# ---------------------------------------------------------------------------

def _valider(increments: np.ndarray) -> np.ndarray:
    """Vérifie l'entrée et la renvoie en tableau 1D de floats."""
    x = np.asarray(increments, dtype=float)
    if x.ndim != 1:
        raise ValueError("increments doit être un tableau 1D")
    if x.size < LONGUEUR_MIN:
        raise ValueError(f"série trop courte : {x.size} points, il en faut au moins {LONGUEUR_MIN}")
    if not np.all(np.isfinite(x)):
        raise ValueError("la série contient des NaN ou des infinis (les retirer avant)")
    if np.ptp(x) == 0:
        raise ValueError("série constante : H n'est pas défini")
    return x


def _tailles_blocs(n: int) -> np.ndarray:
    """Tailles de blocs entières réparties logarithmiquement entre 10 et n // 4."""
    tailles = np.logspace(np.log10(TAILLE_BLOC_MIN), np.log10(n // 4), NB_TAILLES)
    return np.unique(np.round(tailles).astype(int))


def _pente_log_log(tailles: list[int], valeurs: list[float]) -> float:
    """Pente de la régression de log(valeurs) sur log(tailles)."""
    if len(tailles) < 3:
        raise ValueError("pas assez de tailles de blocs exploitables pour la régression")
    return float(np.polyfit(np.log(tailles), np.log(valeurs), 1)[0])


def _autocorrelation_ordre_1(x: np.ndarray) -> float:
    centre = x - x.mean()
    return float(np.dot(centre[1:], centre[:-1]) / np.dot(centre, centre))


def _q_andrews(n: int, rho: float) -> int:
    """Nombre de retards par défaut : règle d'Andrews (1991), celle utilisée par Lo.

    q = partie entière de (3n/2)^(1/3) * (2|rho| / (1 - rho²))^(2/3),
    où rho est l'autocorrélation d'ordre 1. On borne q à n // 4.
    """
    rho = min(abs(rho), 0.99)
    q = (1.5 * n) ** (1 / 3) * (2 * rho / (1 - rho**2)) ** (2 / 3)
    return min(int(q), n // 4)


def _rs_blocs(blocs: np.ndarray, q: int) -> np.ndarray:
    """Statistique R/S de chaque ligne de `blocs`.

    q = 0 : écart-type usuel (Mandelbrot). q > 0 : variance de long terme de
    Newey-West, avec les poids de Bartlett 1 - j / (q + 1) (Lo 1991).
    Les blocs de variance nulle sont écartés.
    """
    n = blocs.shape[1]
    centres = blocs - blocs.mean(axis=1, keepdims=True)
    cumuls = np.cumsum(centres, axis=1)
    etendue = cumuls.max(axis=1) - cumuls.min(axis=1)

    variance = np.mean(centres**2, axis=1)
    for j in range(1, q + 1):
        gamma_j = np.sum(centres[:, j:] * centres[:, :-j], axis=1) / n
        variance += 2 * (1 - j / (q + 1)) * gamma_j

    # un bloc constant (prix figé plusieurs jours) n'a pas de R/S
    valides = (np.ptp(blocs, axis=1) > 0) & (variance > 0)
    return etendue[valides] / np.sqrt(variance[valides])


def _verifier_q(q: int | None) -> None:
    if q is not None and (not isinstance(q, (int, np.integer)) or q < 0):
        raise ValueError("q doit être un entier >= 0")


# ---------------------------------------------------------------------------
# fonctions du contrat d'interface
# ---------------------------------------------------------------------------

def hurst_rs(increments: np.ndarray, modified: bool = False, q: int | None = None) -> float:
    """Statistique R/S de Mandelbrot (ou version modifiée de Lo 1991 si modified=True).

    La série est découpée en blocs disjoints de taille n (de 10 à N // 4). Pour
    chaque taille on moyenne R/S sur les blocs, puis H est la pente de
    log(R/S moyen) sur log(n).

    Paramètres
    ----------
    increments : incréments (rendements), au moins 100 valeurs finies
    modified : si True, le dénominateur est l'écart-type de long terme de Newey-West
    q : nombre de retards (ignoré si modified=False). Par défaut, règle d'Andrews
        appliquée à chaque taille de bloc avec l'autocorrélation d'ordre 1 de la
        série complète. Une valeur imposée est bornée à n - 1 sur les petits blocs.

    Remarque : l'article de Lo propose un TEST calculé sur toute la série (voir
    lo_statistic). La régression sur des blocs avec son dénominateur en est une
    adaptation pour obtenir un H comparable aux autres méthodes.
    """
    x = _valider(increments)
    _verifier_q(q)
    rho = _autocorrelation_ordre_1(x) if modified and q is None else 0.0

    tailles, moyennes = [], []
    for n in _tailles_blocs(x.size):
        k = x.size // n
        blocs = x[: k * n].reshape(k, n)
        if not modified:
            retards = 0
        elif q is None:
            retards = _q_andrews(n, rho)
        else:
            retards = min(q, n - 1)
        rs = _rs_blocs(blocs, retards)
        if rs.size:
            tailles.append(n)
            moyennes.append(rs.mean())
    return _pente_log_log(tailles, moyennes)


def hurst_gph(increments: np.ndarray, power: float = 0.5) -> float:
    """Estimateur de Geweke et Porter-Hudak (périodogramme), H = d + 1/2.

    Paramètres
    ----------
    increments : incréments (rendements), au moins 100 valeurs finies
    power : on garde les m = partie entière de N^power premières fréquences de Fourier
    """
    d, _ = gph_regression(increments, power)
    return d + 0.5


def hurst_dfa(increments: np.ndarray) -> float:
    """Detrended fluctuation analysis d'ordre 1.

    1. Profil : somme cumulée des incréments centrés.
    2. Pour chaque taille de boîte s (de 10 à N // 4), on découpe le profil depuis
       le début puis depuis la fin (pour utiliser tous les points).
    3. Dans chaque boîte on retire la droite des moindres carrés.
    4. F(s) = racine de la moyenne des résidus au carré. H = pente de log F sur log s.
    """
    x = _valider(increments)
    profil = np.cumsum(x - x.mean())

    tailles, fluctuations = [], []
    for s in _tailles_blocs(x.size):
        k = x.size // s
        boites = np.vstack(
            [profil[: k * s].reshape(k, s), profil[x.size - k * s :].reshape(k, s)]
        )
        t = np.arange(s) - (s - 1) / 2          # temps centré : formule de la pente plus simple
        pentes = boites @ t / (t @ t)
        residus = boites - boites.mean(axis=1, keepdims=True) - pentes[:, None] * t
        f = np.sqrt(np.mean(residus**2))
        if f > 0:
            tailles.append(s)
            fluctuations.append(f)
    return _pente_log_log(tailles, fluctuations)


# ---------------------------------------------------------------------------
# compléments (hors contrat) pour juger si un H est significatif
# ---------------------------------------------------------------------------

def gph_regression(increments: np.ndarray, power: float = 0.5) -> tuple[float, float]:
    """Régression GPH : renvoie (d, écart-type asymptotique de d).

    On régresse log I(λ_j) sur log(4 sin²(λ_j / 2)), j = 1..m : la pente vaut -d.
    La variance asymptotique de d est π² / (6 Σ (X_j - moyenne)²).
    """
    x = _valider(increments)
    if not 0 < power < 1:
        raise ValueError("power doit être strictement entre 0 et 1")
    n = x.size
    m = int(n**power + 1e-9)
    if m < 4 or m >= n // 2:
        raise ValueError(f"nombre de fréquences m = {m} inadapté à N = {n} (changer power)")

    frequences = 2 * np.pi * np.arange(1, m + 1) / n
    periodogramme = np.abs(np.fft.rfft(x - x.mean())[1 : m + 1]) ** 2 / (2 * np.pi * n)
    if np.any(periodogramme <= 0):
        raise ValueError("périodogramme nul à certaines fréquences : régression impossible")

    regresseur = np.log(4 * np.sin(frequences / 2) ** 2)
    ecarts = regresseur - regresseur.mean()
    pente = np.dot(ecarts, np.log(periodogramme)) / np.dot(ecarts, ecarts)
    ecart_type = np.pi / np.sqrt(6 * np.dot(ecarts, ecarts))
    return float(-pente), float(ecart_type)


def lo_statistic(increments: np.ndarray, q: int | None = None) -> tuple[float, int]:
    """Statistique de test de Lo (1991) sur toute la série : renvoie (V, q utilisé).

    V = (R/S modifié) / racine(N). Au seuil de 5 %, on rejette l'absence de mémoire
    longue si V sort de LO_BORNES_95. V grand : persistance ; V petit : anti-persistance.
    """
    x = _valider(increments)
    _verifier_q(q)
    if q is None:
        q = _q_andrews(x.size, _autocorrelation_ordre_1(x))
    q = min(int(q), x.size - 1)
    rs = _rs_blocs(x[None, :], q)
    if not rs.size:
        raise ValueError("variance de long terme nulle : statistique non définie")
    return float(rs[0] / np.sqrt(x.size)), q


# ---------------------------------------------------------------------------
# adaptateurs au format de estimate_hurst (phase multi-actifs, janvier 2027)
# ---------------------------------------------------------------------------
# Mathias branche ces deux fonctions dans pi2.estimators.api.estimate_hurst
# (méthodes "rs" et "gph"). Format commun : dict(H, C, ci_low, ci_high, n).
# C n'a pas de sens pour R/S et GPH : NaN.

ENTREES = ("increments", "path")


def _vers_increments(x: np.ndarray, input: str) -> np.ndarray:
    """Les estimateurs de ce fichier travaillent sur les incréments : on différencie un chemin."""
    if input not in ENTREES:
        raise ValueError(f"input doit valoir {ENTREES}, pas {input!r}")
    x = np.asarray(x, dtype=float)
    return np.diff(x) if input == "path" else x


def ic_sous_echantillons(
    estimateur, increments: np.ndarray, n_blocs: int = 5, alpha: float = 0.05
) -> tuple[float, float]:
    """Intervalle de confiance approché par sous-échantillons contigus.

    On coupe la série en n_blocs morceaux consécutifs, on estime H sur chacun, et on
    prend moyenne ± t_{n_blocs-1} * écart-type / racine(n_blocs), centré sur le H de la
    série complète. Simple et sans hypothèse de loi, mais un peu large (chaque bloc est
    plus court, donc plus bruité) et les blocs ne sont pas indépendants si H > 0,5.
    Renvoie (NaN, NaN) si les blocs sont trop courts pour l'estimateur.
    """
    from scipy.stats import t as loi_t

    x = np.asarray(increments, dtype=float)
    taille = x.size // n_blocs
    if n_blocs < 2 or taille < LONGUEUR_MIN:
        return float("nan"), float("nan")
    valeurs = []
    for k in range(n_blocs):
        try:
            valeurs.append(float(estimateur(x[k * taille : (k + 1) * taille])))
        except ValueError:
            continue
    if len(valeurs) < 2:
        return float("nan"), float("nan")
    centre = float(estimateur(x))
    demi = loi_t.ppf(1 - alpha / 2, len(valeurs) - 1) * np.std(valeurs, ddof=1) / np.sqrt(len(valeurs))
    return float(centre - demi), float(centre + demi)


def resultat_rs(
    x: np.ndarray,
    input: str = "increments",
    modified: bool = False,
    q: int | None = None,
    n_blocs: int = 5,
    alpha: float = 0.05,
) -> dict:
    """hurst_rs au format de estimate_hurst ; IC par sous-échantillons (pas de loi asymptotique simple)."""
    inc = _valider(_vers_increments(x, input))
    estimateur = lambda y: hurst_rs(y, modified=modified, q=q)  # noqa: E731
    bas, haut = ic_sous_echantillons(estimateur, inc, n_blocs, alpha)
    return {"H": estimateur(inc), "C": float("nan"), "ci_low": bas, "ci_high": haut, "n": int(inc.size)}


def resultat_gph(
    x: np.ndarray, input: str = "increments", power: float = 0.5, alpha: float = 0.05
) -> dict:
    """hurst_gph au format de estimate_hurst ; IC asymptotique normal de d (Geweke et Porter-Hudak)."""
    from scipy.stats import norm

    inc = _vers_increments(x, input)
    d, ecart_type = gph_regression(inc, power)
    z = norm.ppf(1 - alpha / 2)
    H = d + 0.5
    return {"H": float(H), "C": float("nan"), "ci_low": float(H - z * ecart_type),
            "ci_high": float(H + z * ecart_type), "n": int(np.asarray(inc).size)}
