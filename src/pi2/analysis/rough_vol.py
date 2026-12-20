"""Volatilité rugueuse : estimation de H sur la log-volatilité par la méthode des moments.

Responsable : Rayan.

Idée (Gatheral, Jaisson et Rosenbaum, « Volatility is rough », 2018) : si
log sigma_t se comporte comme un fBm de paramètre H, alors pour tout q > 0

    m(q, Δ) = moyenne_t | log sigma_{t+Δ} - log sigma_t |^q  ≈  K_q * Δ^(q H).

Donc pour chaque q, la régression de log m(q, Δ) sur log Δ est une DROITE de pente
zeta_q = q H, et zeta_q est lui-même linéaire en q (pas de multifractalité). On
vérifie les deux sur la figure plot_moments :
    - à gauche, les droites log m sur log Δ (une par q) ;
    - à droite, zeta_q en fonction de q, qui doit être alignée sur la droite q * H.
H < 0,5 : volatilité « rugueuse » (anti-persistante aux petites échelles).

On prend H = pente de la régression de zeta_q sur q passant par l'origine, et C tel
que m(2, Δ) ≈ C² Δ^(2H) (Δ en jours), comme dans la convention de Coeurjolly.

Attention : une vol calculée sur une fenêtre glissante de w jours est LISSÉE ; aux
retards Δ < w elle varie peu et la pente est tirée vers 1. On commence donc les
retards à Δ = w (lags_pour_fenetre). Avec window = 1 (Parkinson ou Garman-Klass
journaliers), on peut partir de Δ = 1, mais le bruit de mesure du proxy (additif
sur le log) tire au contraire H vers le bas aux petits retards.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

Q_DEFAUT = (0.5, 1.0, 1.5, 2.0, 3.0)
NB_RETARDS = 15
LAG_MAX_DEFAUT = 50


def lags_pour_fenetre(window: int = 1, n: int | None = None, nb: int = NB_RETARDS) -> np.ndarray:
    """Retards Δ répartis logarithmiquement de max(1, window) à max(50, 4 * window).

    Si la longueur n de la série est donnée, Δ_max est borné à n // 10 pour garder
    assez de couples (t, t + Δ) à chaque retard.
    """
    debut = max(1, int(window))
    fin = max(LAG_MAX_DEFAUT, 4 * debut)
    if n is not None:
        fin = min(fin, max(debut + 2, n // 10))
    lags = np.unique(np.round(np.logspace(np.log10(debut), np.log10(fin), nb)).astype(int))
    return lags[lags >= 1]


def _valider_log_vol(log_vol) -> np.ndarray:
    x = np.asarray(log_vol, dtype=float)
    if x.ndim != 1:
        raise ValueError("log_vol doit être un tableau 1D")
    if not np.all(np.isfinite(x)):
        raise ValueError("log_vol contient des NaN ou des infinis (les retirer avant)")
    if x.size < 50:
        raise ValueError(f"série trop courte : {x.size} points")
    if np.ptp(x) == 0:
        raise ValueError("série constante : H n'est pas défini")
    return x


def moments_empiriques(log_vol, q_list=Q_DEFAUT, lags=None) -> pd.DataFrame:
    """Tableau m(q, Δ) : une ligne par retard Δ, une colonne par q."""
    x = _valider_log_vol(log_vol)
    q_list = tuple(float(q) for q in q_list)
    if any(q <= 0 for q in q_list):
        raise ValueError("les q doivent être > 0")
    lags = lags_pour_fenetre(1, x.size) if lags is None else np.asarray(lags, dtype=int)
    if lags.size < 3 or lags.min() < 1 or lags.max() >= x.size // 2:
        raise ValueError(f"retards inadaptés ({lags.tolist()}) pour N = {x.size}")
    lignes = {}
    for d in lags:
        ecarts = np.abs(x[d:] - x[:-d])
        lignes[int(d)] = [np.mean(ecarts**q) for q in q_list]
    table = pd.DataFrame.from_dict(lignes, orient="index", columns=list(q_list))
    table.index.name = "lag"
    if (table <= 0).any().any():
        raise ValueError("moment nul à un retard : série figée ?")
    return table


def regression_moments(m: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque q : pente zeta_q de log m(q, Δ) sur log Δ, ordonnée, R² et H_q = zeta_q / q."""
    log_lag = np.log(m.index.to_numpy(dtype=float))
    lignes = []
    for q in m.columns:
        y = np.log(m[q].to_numpy())
        pente, ordonnee = np.polyfit(log_lag, y, 1)
        residus = y - (ordonnee + pente * log_lag)
        r2 = 1 - np.sum(residus**2) / np.sum((y - y.mean()) ** 2)
        lignes.append({"q": float(q), "zeta": float(pente), "intercept": float(ordonnee),
                       "r2": float(r2), "H_q": float(pente / q)})
    return pd.DataFrame(lignes)


def _h_depuis_zeta(reg: pd.DataFrame) -> float:
    """Pente de zeta_q sur q par moindres carrés passant par l'origine."""
    q, z = reg["q"].to_numpy(), reg["zeta"].to_numpy()
    return float(np.dot(q, z) / np.dot(q, q))


def _h_seul(log_vol, q_list, lags) -> float:
    return _h_depuis_zeta(regression_moments(moments_empiriques(log_vol, q_list, lags)))


def estimate_h_moments(
    log_vol,
    q_list=Q_DEFAUT,
    lags=None,
    n_blocs: int = 5,
    alpha: float = 0.05,
) -> dict:
    """H de la log-volatilité par la méthode des moments.

    Paramètres
    ----------
    log_vol : série log sigma_t (sortie de build_vol_series avec log=True), en niveau
    q_list : ordres des moments
    lags : retards Δ (jours). Par défaut lags_pour_fenetre(1, N)
    n_blocs : nombre de sous-échantillons contigus pour l'intervalle de confiance
    alpha : niveau de l'IC (0,05 -> 95 %)

    Retour
    ------
    dict au format commun (H, C, ci_low, ci_high, n) + détails :
        zeta (dict q -> pente), H_q (dict q -> zeta_q / q), r2_min (plus petit R² des
        droites log-log : la linéarité), lag_min, lag_max, table (m(q, Δ)), regression.
    L'IC vient des sous-échantillons (approché ; NaN si les blocs sont trop courts).
    """
    from scipy.stats import t as loi_t

    x = _valider_log_vol(log_vol)
    lags = lags_pour_fenetre(1, x.size) if lags is None else np.asarray(lags, dtype=int)
    table = moments_empiriques(x, q_list, lags)
    reg = regression_moments(table)
    H = _h_depuis_zeta(reg)

    # C : m(2, Δ) ≈ C² Δ^(2H) ; on recalcule l'ordonnée avec la pente imposée 2H
    C = float("nan")
    if 2.0 in table.columns:
        log_lag = np.log(table.index.to_numpy(dtype=float))
        C = float(np.exp(0.5 * np.mean(np.log(table[2.0].to_numpy()) - 2 * H * log_lag)))

    bas = haut = float("nan")
    taille = x.size // n_blocs if n_blocs >= 2 else 0
    if taille > 2 * lags.max() and taille >= 50:
        valeurs = []
        for k in range(n_blocs):
            try:
                valeurs.append(_h_seul(x[k * taille : (k + 1) * taille], q_list, lags))
            except ValueError:
                continue
        if len(valeurs) >= 2:
            demi = loi_t.ppf(1 - alpha / 2, len(valeurs) - 1) * np.std(valeurs, ddof=1) / np.sqrt(len(valeurs))
            bas, haut = H - demi, H + demi

    return {
        "H": H, "C": C, "ci_low": float(bas), "ci_high": float(haut), "n": int(x.size),
        "zeta": dict(zip(reg["q"], reg["zeta"])),
        "H_q": dict(zip(reg["q"], reg["H_q"])),
        "r2_min": float(reg["r2"].min()),
        "lag_min": int(lags.min()), "lag_max": int(lags.max()),
        "table": table, "regression": reg,
    }


# ---------------------------------------------------------------------------
# H par plusieurs méthodes (moments + R/S + GPH via estimate_hurst)
# ---------------------------------------------------------------------------

try:  # API commune de Mathias, si elle est déjà sur main
    from pi2.estimators.api import estimate_hurst as _estimate_hurst
except ImportError:  # repli : mes adaptateurs de benchmarks.py, même format de sortie
    _estimate_hurst = None


def _hurst_api(x: np.ndarray, method: str) -> dict:
    """estimate_hurst(x, method, input="path") si l'API existe, sinon repli local."""
    if _estimate_hurst is not None:
        return _estimate_hurst(x, method=method, input="path")
    from pi2.estimators.benchmarks import resultat_gph, resultat_rs

    return {"rs": resultat_rs, "gph": resultat_gph}[method](x, input="path")


def hurst_log_vol(log_vol, methods=("moments", "rs", "gph"), lags=None) -> pd.DataFrame:
    """H de la log-vol par plusieurs méthodes ; une ligne par méthode (format tidy).

    La log-vol est un NIVEAU (comme un log-prix) : R/S et GPH travaillent sur ses
    incréments, d'où input="path".
    """
    x = _valider_log_vol(log_vol)
    lignes = []
    for methode in methods:
        try:
            if methode == "moments":
                res = estimate_h_moments(x, lags=lags)
                extra = {"r2_min": res["r2_min"], "lag_min": res["lag_min"], "lag_max": res["lag_max"]}
            else:
                res = _hurst_api(x, methode)
                extra = {}
            lignes.append({"method": methode, "H": res["H"], "C": res.get("C", np.nan),
                           "ci_low": res["ci_low"], "ci_high": res["ci_high"], "n": res["n"], **extra})
        except ValueError as erreur:
            lignes.append({"method": methode, "H": np.nan, "note": str(erreur)})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# figure de vérification de la linéarité
# ---------------------------------------------------------------------------

def plot_moments(resultat: dict, title: str = "", path: str | Path | None = None):
    """Figure à deux panneaux à partir de la sortie de estimate_h_moments.

    Gauche : log m(q, Δ) en fonction de log Δ, points et droites ajustées.
    Droite : zeta_q en fonction de q et la droite q * H (linéarité en q).
    """
    import matplotlib.pyplot as plt

    table, reg, H = resultat["table"], resultat["regression"], resultat["H"]
    couleurs = plt.cm.viridis(np.linspace(0.1, 0.85, len(reg)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    log_lag = np.log(table.index.to_numpy(dtype=float))
    for couleur, (_, ligne) in zip(couleurs, reg.iterrows()):
        q = ligne["q"]
        ax1.plot(log_lag, np.log(table[q]), "o", color=couleur, ms=4)
        ax1.plot(log_lag, ligne["intercept"] + ligne["zeta"] * log_lag, "-", color=couleur,
                 label=f"q = {q:g} : pente {ligne['zeta']:.3f} (R² {ligne['r2']:.3f})")
    ax1.set_xlabel("log Δ (jours)")
    ax1.set_ylabel("log m(q, Δ)")
    ax1.legend(fontsize=7)
    ax1.set_title("Droites des moments")

    q = reg["q"].to_numpy()
    ax2.plot(q, reg["zeta"], "o", color="#257de0", label="zeta_q estimé")
    grille = np.linspace(0, q.max() * 1.05, 50)
    ax2.plot(grille, H * grille, "-", color="#0f4a96", label=f"q × H, H = {H:.3f}")
    ax2.plot(grille, 0.5 * grille, ":", color="grey", label="q × 0,5 (brownien)")
    ax2.set_xlabel("q")
    ax2.set_ylabel("zeta_q")
    ax2.legend(fontsize=8)
    ax2.set_title("Linéarité en q")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
