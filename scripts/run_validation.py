"""Validation Monte Carlo des estimateurs 1 à 4 (variations discrètes) sur du fBm simulé.

Responsable : Alexis.

Produit :
- reports/validation_montecarlo.csv : biais, écart-type, RMSE par estimateur, H et N,
  avec l'écart-type asymptotique sigma / (sqrt(N) log N) pour les estimateurs 1 et 2 ;
- reports/sigma2_asymptotique.csv : sigma^2 des filtres a1 et a2 en fonction de H ;
- reports/figures/alexis_*.png : biais, RMSE, écart-type empirique vs asymptotique,
  histogrammes et QQ-plots de sqrt(N) log N (H_hat - H) / sigma.

Les estimateurs sont pris dans pi2.estimators.discrete_variations (module de
Mathias) via le contrat d'interface. Tant que ce module n'est qu'un stub, le
script utilise une implémentation de secours (marquée « secours » dans le CSV)
pour pouvoir avancer ; elle disparaît d'elle-même dès que le module est fusionné.

Usage :
    python scripts/run_validation.py               # N = 500, 2000, 5000 ; 200 répétitions
    python scripts/run_validation.py --rapide      # version courte pour vérifier
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402

# comme dans les autres scripts : on ajoute src/ au chemin pour que ça marche
# aussi sans "pip install -e ." (ajouté à la relecture, Jennifer)
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pi2.estimators.discrete_variations as vd  # noqa: E402
from pi2.analysis.montecarlo import (  # noqa: E402
    asym_std,
    asym_std_fn,
    pi_filtre,
    sigma2_asymptotique,
    simulate_estimates,
    summarize,
)

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAPPORTS = RACINE / "reports"
DOSSIER_FIGURES = DOSSIER_RAPPORTS / "figures"


# ---------------------------------------------------------------------------
# implémentation de secours des estimateurs 1 à 4 (en attendant Mathias)
# ---------------------------------------------------------------------------

def _dilate(a: np.ndarray, m: int) -> np.ndarray:
    """Filtre dilaté a^m : a^m_{q m} = a_q, zéros ailleurs."""
    am = np.zeros((len(a) - 1) * m + 1)
    am[::m] = a
    return am


def _s_n(x: np.ndarray, a: np.ndarray, m: int = 1) -> float:
    """S_N(a^m) = moyenne des V_i^2, V_i = sum_q a^m_q x[i + q]."""
    v = np.correlate(x, _dilate(a, m), mode="valid")
    return float(np.mean(v**2))


def _secours_known_scale(x: np.ndarray, filt: str = "a1") -> float:
    """Estimateurs 1 et 2 : H solution de S_N(a) = pi^a_H(0) N^(-2H) (C = 1)."""
    a = vd.FILTERS[filt]
    N = len(x)
    log_s = np.log(_s_n(x, a))

    def ecart(H: float) -> float:
        return np.log(pi_filtre(0.0, H, a)) - 2 * H * np.log(N) - log_s

    bas, haut = 1e-4, 1 - 1e-4
    if ecart(bas) * ecart(haut) > 0:  # pas de racine dans ]0, 1[ : on borne
        return bas if abs(ecart(bas)) < abs(ecart(haut)) else haut
    return float(optimize.brentq(ecart, bas, haut))


def _cov_log_s(H: float, a: np.ndarray, M: int, L: int = 500) -> np.ndarray:
    """Covariance asymptotique (à 2/N près) des log S_N(a^m), m = 1..M."""
    i = np.arange(-L, L + 1, dtype=float)
    filtres = [_dilate(a, m) for m in range(1, M + 1)]

    def pi_croise(f: np.ndarray, g: np.ndarray) -> np.ndarray:
        ecarts = np.subtract.outer(np.arange(len(f)), np.arange(len(g))).ravel()
        poids = np.outer(f, g).ravel()
        return -0.5 * np.sum(poids * np.abs(i[:, None] + ecarts) ** (2 * H), axis=1)

    pi0 = [pi_croise(f, f)[L] for f in filtres]
    sigma = np.empty((M, M))
    for j in range(M):
        for k in range(j, M):
            rho = pi_croise(filtres[j], filtres[k]) / np.sqrt(pi0[j] * pi0[k])
            sigma[j, k] = sigma[k, j] = np.sum(rho**2)
    return sigma


def _secours_H_C(x: np.ndarray, filt: str = "a1", M: int = 5, weighted: bool = False) -> tuple[float, float]:
    """Estimateurs 3 (filtre a1) et 4 (filtre a2) : régression de log S_N(a^m) sur log m (pente 2H).

    weighted=False : moindres carrés ordinaires ;
    weighted=True : moindres carrés généralisés avec la covariance asymptotique
    des log S_N(a^m), calculée au H donné par la régression ordinaire.
    """
    a = vd.FILTERS[filt]
    N = len(x)
    log_m = np.log(np.arange(1, M + 1))
    y = np.log([_s_n(x, a, m) for m in range(1, M + 1)])
    X = np.column_stack([np.ones(M), log_m])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    if weighted:
        H0 = float(np.clip(coef[1] / 2, 0.01, 0.99))
        W = np.linalg.inv(_cov_log_s(H0, a, M))
        coef = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    H = float(coef[1] / 2)
    # ordonnée à l'origine = log(C^2 pi^a_H(0) N^(-2H))
    C2 = np.exp(coef[0]) * N ** (2 * H) / pi_filtre(0.0, min(max(H, 1e-4), 1 - 1e-4), a)
    return H, float(np.sqrt(C2))


def _module_mathias_disponible() -> bool:
    x = np.cumsum(np.random.default_rng(0).standard_normal(256)) / 16
    try:
        vd.estimate_H_known_scale(x, "a1")
        vd.estimate_H_C(x, "a1")
    except NotImplementedError:
        return False
    return True


def choisir_estimateurs() -> tuple[dict[str, tuple[Callable, str | None]], str]:
    """Estimateurs 1 à 4 : nom -> (fonction x -> H, filtre pour l'écart-type asymptotique)."""
    if _module_mathias_disponible():
        known, reg, source = vd.estimate_H_known_scale, vd.estimate_H_C, "module de Mathias"
    else:
        known, reg, source = _secours_known_scale, _secours_H_C, "secours (module de Mathias non fusionné)"
    estimateurs: dict[str, tuple[Callable, str | None]] = {
        "1 (a1, C connu)": (lambda x: known(x, "a1"), "a1"),
        "2 (a2, C connu)": (lambda x: known(x, "a2"), "a2"),
    }
    # numérotation du contrat d'équipe : estimateur 3 = régression avec a1, estimateur 4 = avec a2,
    # chacun en moindres carrés ordinaires (MCO) ou pondérés
    for num, filt in (("3", "a1"), ("4", "a2")):
        estimateurs[f"{num} ({filt}, MCO, M=5)"] = (lambda x, f=filt: reg(x, f, 5, False)[0], None)
        estimateurs[f"{num} ({filt}, pondéré, M=5)"] = (lambda x, f=filt: reg(x, f, 5, True)[0], None)
    return estimateurs, source


# ---------------------------------------------------------------------------
# calculs
# ---------------------------------------------------------------------------

def table_sigma2(H_grille: np.ndarray) -> pd.DataFrame:
    """sigma^2 de a1 (tronqué à 1000, et limite avec correction de queue) et de a2."""
    return pd.DataFrame({
        "H": H_grille,
        "sigma2_a1_L1000": [sigma2_asymptotique(H, "a1") for H in H_grille],
        "sigma2_a1_limite": [sigma2_asymptotique(H, "a1", correction_queue=True) for H in H_grille],
        "sigma2_a2": [sigma2_asymptotique(H, "a2") for H in H_grille],
    })


def lancer(H_list, N_list, n_rep: int, seed: int) -> tuple[pd.DataFrame, dict, str]:
    estimateurs, source = choisir_estimateurs()
    tableaux, brutes = [], {}
    for nom, (fn, filt) in estimateurs.items():
        t0 = time.perf_counter()
        # même graine pour tous les estimateurs : ils voient les mêmes trajectoires
        est = simulate_estimates(fn, H_list, N_list, n_rep, seed=seed)
        df = summarize(est, asym_std_fn(filt) if filt else None)
        df["asym_std_n_fini"] = (
            [asym_std(H, N, filt, correction_n_fini=True) for H, N in zip(df.H_true, df.N)] if filt else np.nan
        )
        print(f"  estimateur {nom:<24} {time.perf_counter() - t0:6.1f} s")
        brutes[nom] = (est, filt)
        df.insert(0, "estimateur", nom)
        tableaux.append(df)
    res = pd.concat(tableaux, ignore_index=True)
    # sigma^2 = inf (a1, H >= 3/4) : le rapport n'a pas de sens, on met NaN plutôt que 0
    fini = np.isfinite(res["asym_std"])
    res["std_sur_asym"] = (res["std"] / res["asym_std"]).where(fini)
    res["asym_std_n_fini"] = res["asym_std_n_fini"].where(fini)
    res["std_sur_asym_n_fini"] = res["std"] / res["asym_std_n_fini"]
    res["source"] = source
    return res, brutes, source


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _par_estimateur(res: pd.DataFrame, colonne: str, titre: str, fichier: str, log: bool = False) -> None:
    noms = res["estimateur"].unique()
    fig, axes = plt.subplots(1, len(noms), figsize=(4 * len(noms), 3.6), sharey=True)
    for ax, nom in zip(np.atleast_1d(axes), noms):
        sous = res[res.estimateur == nom]
        for H, g in sous.groupby("H_true"):
            ax.plot(g["N"], g[colonne], "o-", label=f"H = {H:g}")
        if colonne == "bias":
            ax.axhline(0, color="grey", lw=0.8)
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        ax.set_title(f"Estimateur {nom}", fontsize=9)
        ax.set_xlabel("N")
    np.atleast_1d(axes)[0].set_ylabel(colonne)
    np.atleast_1d(axes)[-1].legend(fontsize=7)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / fichier, dpi=130)
    plt.close(fig)


def figure_std_vs_asym(res: pd.DataFrame) -> None:
    sous = res[res["asym_std"].notna() & np.isfinite(res["asym_std"])]
    noms = sous["estimateur"].unique()
    fig, axes = plt.subplots(1, len(noms), figsize=(5 * len(noms), 3.8))
    for ax, nom in zip(np.atleast_1d(axes), noms):
        for i, (H, g) in enumerate(sous[sous.estimateur == nom].groupby("H_true")):
            c = f"C{i}"
            ax.plot(g["N"], g["std"], "o-", color=c, label=f"H = {H:g} empirique")
            ax.plot(g["N"], g["asym_std"], "--", color=c)
            ax.plot(g["N"], g["asym_std_n_fini"], ":", color=c)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N")
        ax.set_ylabel("écart-type de H_hat")
        ax.set_title(f"Estimateur {nom} \n(tirets : sigma/(sqrt(N) log N) ; pointillés : correction N fini)", fontsize=8)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "alexis_std_vs_asymptotique.png", dpi=130)
    plt.close(fig)


def figure_normalite(brutes: dict, H_list, N: int) -> None:
    """Histogrammes et QQ-plots de Z = sqrt(N) log N (H_hat - H) / sigma, attendu N(0, 1)."""
    cas = [(nom, filt, H) for nom, (_, filt) in brutes.items() if filt for H in H_list
           if np.isfinite(sigma2_asymptotique(H, filt))]
    if not cas:
        return
    fig, axes = plt.subplots(2, len(cas), figsize=(2.6 * len(cas), 5.2))
    axes = np.asarray(axes).reshape(2, -1)
    grille = np.linspace(-4, 4, 200)
    for j, (nom, filt, H) in enumerate(cas):
        est = brutes[nom][0][(float(H), int(N))]
        est = est[np.isfinite(est)]
        z = np.sqrt(N) * np.log(N) * (est - H) / np.sqrt(sigma2_asymptotique(H, filt))
        axes[0, j].hist(z, bins=25, density=True, color="C0", alpha=0.7)
        axes[0, j].plot(grille, stats.norm.pdf(grille), "k-", lw=1)
        axes[0, j].set_title(f"{filt}, H={H:g}", fontsize=8)
        stats.probplot(z, dist="norm", plot=axes[1, j])
        axes[1, j].plot(grille, grille, "k:", lw=0.8)
        axes[1, j].set_title("")
        axes[1, j].set_xlabel("quantiles N(0,1)", fontsize=7)
        axes[1, j].set_ylabel("")
        axes[1, j].tick_params(labelsize=6)
        axes[0, j].tick_params(labelsize=6)
    fig.suptitle(f"sqrt(N) log N (H_hat - H) / sigma, N = {N} (haut : histogrammes, bas : QQ-plots)")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "alexis_normalite_asymptotique.png", dpi=130)
    plt.close(fig)


def figure_sigma2(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(table["H"], table["sigma2_a1_L1000"], label="a1, |i| <= 1000")
    ax.plot(table["H"], table["sigma2_a1_limite"], "--", label="a1, limite (correction de queue)")
    ax.plot(table["H"], table["sigma2_a2"], label="a2")
    ax.axvline(0.75, color="grey", lw=0.8, ls=":")
    ax.set_ylim(0, 3)
    ax.set_xlabel("H")
    ax.set_ylabel("sigma²")
    ax.set_title("Variance asymptotique des estimateurs 1 (a1) et 2 (a2)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "alexis_sigma2.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--N", type=int, nargs="+", default=[500, 2000, 5000])
    parser.add_argument("--H", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.8])
    parser.add_argument("--n-rep", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rapide", action="store_true", help="N = 256, 512 ; 30 répétitions")
    args = parser.parse_args()
    if args.rapide:
        args.N, args.n_rep = [256, 512], 30

    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    table = table_sigma2(np.round(np.arange(0.05, 0.96, 0.05), 2))
    table.to_csv(DOSSIER_RAPPORTS / "sigma2_asymptotique.csv", index=False, float_format="%.4f")
    figure_sigma2(table)

    print(f"Monte Carlo : H = {args.H}, N = {args.N}, {args.n_rep} répétitions, graine {args.seed}")
    res, brutes, source = lancer(args.H, args.N, args.n_rep, args.seed)
    print(f"Estimateurs utilisés : {source}")
    res.to_csv(DOSSIER_RAPPORTS / "validation_montecarlo.csv", index=False, float_format="%.5f")

    _par_estimateur(res, "bias", "Biais de H_hat", "alexis_biais.png")
    _par_estimateur(res, "rmse", "RMSE de H_hat", "alexis_rmse.png", log=True)
    figure_std_vs_asym(res)
    figure_normalite(brutes, args.H, max(args.N))

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(res.drop(columns=["source"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
