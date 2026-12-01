"""Compare les estimateurs de H : sur du fBm simulé, puis sur les séries journalières de data/raw/.

En attendant l'export Bloomberg, data/raw/ contient des données GRATUITES Yahoo
Finance (fichiers *_yahoo.csv, créés par scripts/download_free_data.py). Le nom
du fichier se retrouve dans la colonne "serie", donc on voit toujours la source.

Utilisation (depuis la racine du dépôt) :
    python scripts/compare_estimators.py
    python scripts/compare_estimators.py --n-rep 20 --n-perm 50     # essai rapide

Sorties :
    reports/comparaison_simulation.csv   méthode, H vrai, N, H moyen, biais, écart-type, RMSE
    reports/comparaison_donnees.csv      un H par série, variable et méthode
    reports/figures/rayan_*.png

Les modules des collègues (simulation, Monte Carlo, variations discrètes, chargeur
Bloomberg) sont utilisés dès qu'ils sont disponibles. Tant qu'une fonction lève
NotImplementedError, le script prend une solution de secours ou saute la méthode,
et l'écrit à l'écran.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from pi2.analysis import montecarlo  # noqa: E402
from pi2.data import bloomberg  # noqa: E402
from pi2.estimators import benchmarks  # noqa: E402
from pi2.estimators import discrete_variations as vd  # noqa: E402
from pi2.fbm import simulation  # noqa: E402

H_LIST = (0.2, 0.5, 0.8)
N_LIST = (500, 2000)
SEED = 2026
EXTENSIONS = {".csv", ".txt", ".xlsx"}

BENCHMARKS: dict[str, Callable] = {
    "R/S": benchmarks.hurst_rs,
    "R/S Lo": partial(benchmarks.hurst_rs, modified=True),
    "GPH": benchmarks.hurst_gph,
    "DFA": benchmarks.hurst_dfa,
}

# bleu du plus clair au plus foncé : H est une grandeur ordonnée
STYLES_H = {0.2: ("#84b9f3", "o"), 0.5: ("#257de0", "s"), 0.8: ("#0f4a96", "^")}


# ---------------------------------------------------------------------------
# disponibilité des modules des collègues
# ---------------------------------------------------------------------------

def _est_disponible(fonction: Callable, *args) -> bool:
    """False tant que la fonction est un stub (NotImplementedError).

    On attrape aussi les autres erreurs : quand le module d'un collègue arrive,
    une erreur sur l'essai (série trop courte, warning transformé en erreur...)
    ne doit pas faire planter toute la comparaison. On l'écrit à l'écran et on
    saute la méthode.
    """
    try:
        fonction(*args)
    except NotImplementedError:
        return False
    except Exception as erreur:  # noqa: BLE001 (on veut vraiment tout attraper ici)
        nom = getattr(fonction, "__name__", getattr(getattr(fonction, "func", None), "__name__", "?"))
        print(f"  {nom} existe mais plante sur l'essai ({type(erreur).__name__} : {erreur}) : ignoré.")
        return False
    return True


@lru_cache(maxsize=None)
def _cholesky_bruit(n_inc: int, H: float) -> np.ndarray:
    """Facteur de Cholesky de la covariance du bruit gaussien fractionnaire (pas 1)."""
    k = np.arange(n_inc, dtype=float)
    gamma = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    ecarts = np.abs(np.subtract.outer(np.arange(n_inc), np.arange(n_inc)))
    return np.linalg.cholesky(gamma[ecarts])


def fbm_secours(n: int, H: float, C: float = 1.0, seed: int | None = None) -> np.ndarray:
    """fBm exact par Cholesky, B(i/n) pour i = 0..n-1, utilisé seulement en secours."""
    bruit = np.random.default_rng(seed).standard_normal(n - 1)
    increments = C * n ** (-H) * (_cholesky_bruit(n - 1, H) @ bruit)
    return np.concatenate([[0.0], np.cumsum(increments)])


def choisir_simulateur() -> tuple[Callable, str]:
    if _est_disponible(simulation.simulate_fbm, 16, 0.5, 1.0, 0):
        return simulation.simulate_fbm, "Wood-Chan (pi2.fbm.simulation)"
    return fbm_secours, "Cholesky (secours, en attendant pi2.fbm.simulation)"


def _vd_connue(x: np.ndarray, filt: str) -> float:
    return float(vd.estimate_H_known_scale(x, filt))


def _vd_regression(x: np.ndarray, filt: str) -> float:
    return float(vd.estimate_H_C(x, filt)[0])


def estimateurs_variations(avec_echelle_connue: bool) -> dict[str, Callable]:
    """Estimateurs de Mathias disponibles (entrée = trajectoire).

    Les estimateurs 1 et 2 supposent C = 1 sur [0, 1] : ils n'ont de sens que sur
    la simulation, pas sur des données réelles.
    """
    t = np.cumsum(np.random.default_rng(0).standard_normal(256)) / 16
    candidats: dict[str, Callable] = {}
    if avec_echelle_connue:
        candidats["VD1 (a1, C=1)"] = partial(_vd_connue, filt="a1")
        candidats["VD2 (a2, C=1)"] = partial(_vd_connue, filt="a2")
    candidats["VD3 (a1, régression)"] = partial(_vd_regression, filt="a1")
    candidats["VD4 (a2, régression)"] = partial(_vd_regression, filt="a2")
    return {nom: fn for nom, fn in candidats.items() if _est_disponible(fn, t)}


# ---------------------------------------------------------------------------
# partie 1 : simulation
# ---------------------------------------------------------------------------

def _sur_trajectoire(estimateur: Callable, x: np.ndarray) -> float:
    """Applique un estimateur d'incréments à une trajectoire."""
    return estimateur(np.diff(x))


def comparer_simulation(h_list, n_list, n_rep: int, seed: int = SEED) -> pd.DataFrame:
    """Biais et RMSE de chaque méthode. Toutes voient les mêmes trajectoires."""
    estimateurs = {nom: partial(_sur_trajectoire, fn) for nom, fn in BENCHMARKS.items()}
    estimateurs.update(estimateurs_variations(avec_echelle_connue=True))

    if _est_disponible(montecarlo.monte_carlo, lambda x: 0.5, [0.5], [128], 2, seed):
        print("Boucle Monte Carlo : pi2.analysis.montecarlo")
        tables = []
        for nom, fn in estimateurs.items():
            table = montecarlo.monte_carlo(fn, list(h_list), list(n_list), n_rep, seed)
            tables.append(table.assign(methode=nom, simulateur="pi2.analysis.montecarlo"))
        resultat = pd.concat(tables, ignore_index=True)
    else:
        simulateur, nom_simulateur = choisir_simulateur()
        print(f"Boucle Monte Carlo : boucle simple ; simulation : {nom_simulateur}")
        graines = np.random.SeedSequence(seed)
        lignes = []
        for H in h_list:
            for N in n_list:
                sous_graines = [int(s.generate_state(1)[0]) for s in graines.spawn(n_rep)]
                trajectoires = [simulateur(N, H, 1.0, s) for s in sous_graines]
                for nom, fn in estimateurs.items():
                    h_est = np.array([fn(x) for x in trajectoires], dtype=float)
                    h_est = h_est[np.isfinite(h_est)]
                    lignes.append(
                        {
                            "methode": nom,
                            "H_true": H,
                            "N": N,
                            "mean": h_est.mean(),
                            "bias": h_est.mean() - H,
                            "std": h_est.std(ddof=1),
                            "rmse": np.sqrt(np.mean((h_est - H) ** 2)),
                            "n_valides": h_est.size,
                            "simulateur": nom_simulateur,
                        }
                    )
        resultat = pd.DataFrame(lignes)

    colonnes = ["methode", "H_true", "N", "mean", "bias", "std", "rmse", "n_valides", "simulateur"]
    return resultat[[c for c in colonnes if c in resultat.columns]]


# ---------------------------------------------------------------------------
# partie 2 : données journalières
# ---------------------------------------------------------------------------

def test_permutation(
    estimateur: Callable, serie: np.ndarray, n_perm: int, rng: np.random.Generator
) -> dict[str, float]:
    """Compare H observé aux H obtenus en mélangeant la série.

    Mélanger détruit toute dépendance dans le temps mais garde la loi des valeurs
    (donc les queues lourdes). On obtient la distribution de H "sans mémoire" pour
    cette longueur, biais de la méthode compris. p_value est unilatérale
    (probabilité d'un H au moins aussi grand sans aucune dépendance).
    """
    h_obs = estimateur(serie)
    nuls = np.array([estimateur(rng.permutation(serie)) for _ in range(n_perm)], dtype=float)
    nuls = nuls[np.isfinite(nuls)]
    bas, haut = np.quantile(nuls, [0.025, 0.975])
    p_value = (1 + np.sum(nuls >= h_obs)) / (1 + nuls.size)
    return {"H": h_obs, "nul_q025": bas, "nul_q975": haut, "p_value": p_value}


def _sur_increments(estimateur: Callable, increments: np.ndarray) -> float:
    """Applique un estimateur de trajectoire à des incréments.

    On retire la moyenne avant de cumuler : |r| et r² sont de moyenne > 0, et leur
    somme cumulée aurait alors une tendance linéaire que le filtre a1 n'élimine pas
    (H tiré vers 1 : 0,90 au lieu de 0,5 sur un bruit blanc |z|). R/S et DFA
    centrent déjà ; a2 n'est pas touché (il élimine les tendances linéaires).
    """
    increments = np.asarray(increments, dtype=float)
    return estimateur(np.cumsum(increments - increments.mean()))


def analyser_serie(nom: str, prix: pd.DataFrame, n_perm: int, seed: int = SEED) -> list[dict]:
    """H des rendements, de |r| et de r² pour une série de prix."""
    r = bloomberg.compute_returns(prix, kind="log")
    proxys = bloomberg.volatility_proxies(r)
    estimateurs = dict(BENCHMARKS)
    for methode, fn in estimateurs_variations(avec_echelle_connue=False).items():
        estimateurs[methode] = partial(_sur_increments, fn)

    rng = np.random.default_rng(seed)
    lignes = []
    for variable, serie in (("r", r), ("abs_r", proxys["abs_r"]), ("r2", proxys["r2"])):
        valeurs = serie.dropna().to_numpy(dtype=float)
        for methode, fn in estimateurs.items():
            ligne = {"serie": nom, "variable": variable, "methode": methode, "N": valeurs.size}
            # si UNE méthode plante sur une série, on perd juste cette case (NaN)
            # et pas toute la série
            try:
                ligne.update(test_permutation(fn, valeurs, n_perm, rng))
            except Exception as erreur:  # noqa: BLE001
                print(f"  {nom} / {variable} / {methode} : erreur ({erreur}), mis à NaN")
                lignes.append(ligne)
                continue
            if methode == "GPH":
                ligne["ecart_type_asymptotique"] = benchmarks.gph_regression(valeurs)[1]
            if methode == "R/S Lo":
                v, q = benchmarks.lo_statistic(valeurs)
                bas, haut = benchmarks.LO_BORNES_95
                ligne.update({"lo_V": v, "lo_q": q, "lo_rejet_5pct": not bas <= v <= haut})
            lignes.append(ligne)
    return lignes


def analyser_donnees(dossier: Path, n_perm: int, seed: int = SEED) -> pd.DataFrame:
    fichiers = sorted(p for p in dossier.glob("*") if p.suffix.lower() in EXTENSIONS)
    if not fichiers:
        print(f"Aucune série dans {dossier} : partie données non exécutée.")
        return pd.DataFrame()

    lignes: list[dict] = []
    for chemin in fichiers:
        # un fichier illisible ou trop court ne bloque pas les autres
        try:
            prix = bloomberg.load_bloomberg_csv(chemin)
            lignes += analyser_serie(chemin.stem, prix, n_perm, seed)
            print(f"  {chemin.name} : analysé ({len(prix)} prix)")
        except NotImplementedError:
            print("pi2.data.bloomberg pas encore fusionné : partie données non exécutée.")
            return pd.DataFrame()
        except ValueError as erreur:
            print(f"  {chemin.name} : ignoré ({erreur})")
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _habiller(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def figure_simulation(table: pd.DataFrame, chemin: Path) -> None:
    """Biais (ligne du haut) et RMSE (ligne du bas), un panneau par taille N."""
    methodes = list(dict.fromkeys(table["methode"]))
    tailles = sorted(table["N"].unique())
    fig, axes = plt.subplots(
        2, len(tailles), figsize=(max(5.0, 0.8 * len(methodes)) * len(tailles), 7),
        sharey="row", squeeze=False,
    )
    for j, N in enumerate(tailles):
        for i, (colonne, titre) in enumerate((("bias", "Biais"), ("rmse", "RMSE"))):
            ax = axes[i, j]
            for k, (H, groupe) in enumerate(table[table["N"] == N].groupby("H_true")):
                couleur, marqueur = STYLES_H.get(H, ("#257de0", "o"))
                y = groupe.set_index("methode").reindex(methodes)[colonne]
                ax.plot(np.arange(len(methodes)) + 0.2 * (k - 1), y, marqueur, color=couleur,
                        markersize=8, label=f"H = {H}")
            if colonne == "bias":
                ax.axhline(0, color="#666666", linewidth=1)
            ax.set_title(f"{titre}, N = {N}")
            ax.set_xticks(range(len(methodes)), methodes, rotation=30, ha="right")
            _habiller(ax)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_donnees(table: pd.DataFrame, chemin: Path) -> None:
    """H par méthode (points) et intervalle à 95 % sans dépendance (barres grises)."""
    series = list(dict.fromkeys(table["serie"]))
    variables = list(dict.fromkeys(table["variable"]))
    methodes = list(dict.fromkeys(table["methode"]))
    fig, axes = plt.subplots(
        len(series), len(variables), figsize=(4.2 * len(variables), 3.2 * len(series)),
        sharey=True, squeeze=False,
    )
    positions = np.arange(len(methodes))
    for i, serie in enumerate(series):
        for j, variable in enumerate(variables):
            ax = axes[i, j]
            masque = (table["serie"] == serie) & (table["variable"] == variable)
            t = table[masque].set_index("methode").reindex(methodes)
            ax.vlines(positions, t["nul_q025"], t["nul_q975"], color="#cccccc", linewidth=9,
                      label="95 % sans dépendance")
            ax.plot(positions, t["H"], "o", color="#257de0", markersize=8, label="H observé")
            ax.axhline(0.5, color="#666666", linewidth=1, linestyle="--")
            ax.set_title(f"{serie} : {variable}")
            ax.set_xticks(positions, methodes, rotation=30, ha="right")
            _habiller(ax)
    axes[0, 0].set_ylabel("H")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    parser = argparse.ArgumentParser(description="Comparaison des estimateurs de H")
    parser.add_argument("--raw", type=Path, default=RACINE / "data" / "raw", help="séries journalières (Bloomberg, ou Yahoo en attendant)")
    parser.add_argument("--out", type=Path, default=RACINE / "reports", help="dossier de sortie")
    parser.add_argument("--n-rep", type=int, default=100, help="répétitions Monte Carlo")
    parser.add_argument("--n-perm", type=int, default=200, help="mélanges du test de permutation")
    args = parser.parse_args(argv)

    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    absents = 4 - len(estimateurs_variations(avec_echelle_connue=True))
    if absents:
        print(f"{absents} estimateur(s) par variations discrètes pas encore disponible(s) : ignoré(s).")

    simulation_df = comparer_simulation(H_LIST, N_LIST, args.n_rep)
    simulation_df.to_csv(args.out / "comparaison_simulation.csv", index=False, float_format="%.4f")
    figure_simulation(simulation_df, figures / "rayan_comparaison_simulation.png")
    print(simulation_df.drop(columns="simulateur", errors="ignore").to_string(index=False))

    donnees_df = analyser_donnees(args.raw, args.n_perm)
    if not donnees_df.empty:
        donnees_df.to_csv(args.out / "comparaison_donnees.csv", index=False, float_format="%.4f")
        figure_donnees(donnees_df, figures / "rayan_comparaison_donnees.png")
        print(donnees_df.to_string(index=False))
    return simulation_df, donnees_df


if __name__ == "__main__":
    main()
