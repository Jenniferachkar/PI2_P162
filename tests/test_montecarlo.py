"""Tests du Monte Carlo et de la variance asymptotique (pi2.analysis.montecarlo).

Le module de Mathias (variations discrètes) n'étant pas encore fusionné, on
utilise un estimateur jouet (estimateur 1, filtre a1, écrit en une ligne) et on
remplace ses fonctions par des mocks qui respectent le contrat d'interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pi2.estimators.discrete_variations as vd
from pi2.analysis.montecarlo import (
    COLONNES,
    asym_std,
    asym_std_fn,
    monte_carlo,
    simulate_estimates,
    summarize,
    ordre_filtre,
    pi_filtre,
    rho_filtre,
    sigma2_asymptotique,
)


def estimateur_a1_jouet(x: np.ndarray) -> float:
    """Estimateur 1 (C = 1, filtre a1) : S_N = N^(-2H)  =>  H = -log S_N / (2 log N)."""
    N = len(x)
    return float(-np.log(np.mean(np.diff(x) ** 2)) / (2 * np.log(N)))


# ---------------------------------------------------------------- variance asymptotique

def test_ordre_des_filtres():
    assert ordre_filtre(np.array([-1.0, 1.0])) == 1
    assert ordre_filtre(np.array([-1.0, 2.0, -1.0])) == 2


def test_pi0_et_rho0():
    # pi^a1(0) = 1 et pi^a2(0) = 4 - 4^H (facteur N^(-2H) retiré)
    assert pi_filtre(0.0, 0.3, "a1") == pytest.approx(1.0)
    assert pi_filtre(0.0, 0.3, "a2") == pytest.approx(4 - 4**0.3)
    assert rho_filtre(0.0, 0.7, "a2") == pytest.approx(1.0)


def test_rho_symetrique():
    i = np.arange(1, 20, dtype=float)
    for filt in ("a1", "a2"):
        np.testing.assert_allclose(rho_filtre(i, 0.3, filt), rho_filtre(-i, 0.3, filt))


def test_brownien_increments_independants():
    np.testing.assert_allclose(rho_filtre(np.arange(1, 10), 0.5, "a1"), 0.0, atol=1e-14)


@pytest.mark.parametrize("H,attendu", [(0.1, 0.68), (0.3, 0.56), (0.5, 0.50)])
def test_sigma2_a1_valeurs_de_coeurjolly(H, attendu):
    assert sigma2_asymptotique(H, "a1") == pytest.approx(attendu, abs=0.005)


def test_sigma2_a1_H07_converge_lentement():
    # Coeurjolly donne 0,79 ; la série tronquée à 1000 vaut 0,866 et sa limite 0,964
    assert sigma2_asymptotique(0.7, "a1") == pytest.approx(0.866, abs=0.002)
    assert sigma2_asymptotique(0.7, "a1", correction_queue=True) == pytest.approx(0.964, abs=0.002)
    # la correction de queue rend le résultat (presque) indépendant de L
    assert sigma2_asymptotique(0.7, "a1", L=10_000, correction_queue=True) == pytest.approx(
        sigma2_asymptotique(0.7, "a1", L=1000, correction_queue=True), abs=1e-3
    )


@pytest.mark.parametrize("H", [0.75, 0.8, 0.95])
def test_sigma2_a1_infini_au_dela_de_trois_quarts(H):
    assert sigma2_asymptotique(H, "a1") == float("inf")


@pytest.mark.parametrize("H,attendu", [(0.1, 0.928), (0.5, 0.75), (0.8, 0.630)])
def test_sigma2_a2(H, attendu):
    # pour a2 la troncature est sans effet (décroissance en i^(4H-8))
    assert sigma2_asymptotique(H, "a2") == pytest.approx(attendu, abs=0.001)
    assert sigma2_asymptotique(H, "a2", L=100) == pytest.approx(sigma2_asymptotique(H, "a2"), abs=1e-6)


def test_asym_std_formule():
    N = 2000
    assert asym_std(0.5, N, "a1") == pytest.approx(np.sqrt(0.5) / (np.sqrt(N) * np.log(N)))
    assert asym_std_fn("a1")(0.5, N) == asym_std(0.5, N, "a1")


def test_correction_n_fini():
    # a1 : pi^a1(0) = 1 ne dépend pas de H, la correction ne change rien
    assert asym_std(0.3, 500, "a1", correction_n_fini=True) == pytest.approx(asym_std(0.3, 500, "a1"))
    # a2 : c(H) = 4 - 4^H, c'/c = -4^H ln 4 / (4 - 4^H)
    H, N = 0.8, 500
    attendu = 2 * np.log(N) / (2 * np.log(N) + 4**H * np.log(4) / (4 - 4**H))
    rapport = asym_std(H, N, "a2", correction_n_fini=True) / asym_std(H, N, "a2")
    assert rapport == pytest.approx(attendu, rel=1e-6)


def test_filtre_inconnu():
    with pytest.raises(ValueError):
        sigma2_asymptotique(0.5, "a3")


# ---------------------------------------------------------------- Monte Carlo

def test_colonnes_et_forme():
    df = monte_carlo(estimateur_a1_jouet, [0.3, 0.7], [128, 256], n_rep=5)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns[: len(COLONNES)]) == COLONNES
    assert len(df) == 4
    assert set(zip(df.H_true, df.N)) == {(0.3, 128), (0.3, 256), (0.7, 128), (0.7, 256)}
    assert df["asym_std"].isna().all()  # pas de fonction asymptotique fournie


def test_reproductible_et_independant_de_l_ordre():
    a = monte_carlo(estimateur_a1_jouet, [0.3, 0.7], [200], n_rep=10, seed=3)
    b = monte_carlo(estimateur_a1_jouet, [0.7, 0.3], [200], n_rep=10, seed=3)
    pd.testing.assert_frame_equal(
        a.sort_values("H_true").reset_index(drop=True), b.sort_values("H_true").reset_index(drop=True)
    )
    c = monte_carlo(estimateur_a1_jouet, [0.3], [200], n_rep=10, seed=4)
    assert c["mean"].iloc[0] != a.loc[a.H_true == 0.3, "mean"].iloc[0]


def test_coherence_des_statistiques():
    df = monte_carlo(estimateur_a1_jouet, [0.4], [300], n_rep=30)
    ligne = df.iloc[0]
    est = simulate_estimates(estimateur_a1_jouet, [0.4], [300], n_rep=30)[(0.4, 300)]
    assert ligne["mean"] == pytest.approx(est.mean())
    assert ligne["bias"] == pytest.approx(est.mean() - 0.4)
    assert ligne["std"] == pytest.approx(est.std(ddof=1))
    assert ligne["rmse"] ** 2 == pytest.approx(np.mean((est - 0.4) ** 2))


@pytest.mark.parametrize("H", [0.3, 0.5])
def test_estimateur_a1_sans_biais_et_ecart_type_asymptotique(H):
    N = 2000
    df = monte_carlo(estimateur_a1_jouet, [H], [N], n_rep=300, asym_std_fn=asym_std_fn("a1"))
    ligne = df.iloc[0]
    assert abs(ligne["bias"]) < 3 * ligne["std"] / np.sqrt(300) + 1e-3
    assert ligne["std"] == pytest.approx(ligne["asym_std"], rel=0.15)


def test_estimateur_renvoyant_un_couple():
    df = monte_carlo(lambda x: (estimateur_a1_jouet(x), 1.0), [0.5], [256], n_rep=5)
    ref = monte_carlo(estimateur_a1_jouet, [0.5], [256], n_rep=5)
    assert df["mean"].iloc[0] == pytest.approx(ref["mean"].iloc[0])


def test_echecs_ignores():
    compteur = {"n": 0}

    def fragile(x):
        compteur["n"] += 1
        if compteur["n"] % 2:
            raise ValueError("échec volontaire")
        return estimateur_a1_jouet(x)

    df = monte_carlo(fragile, [0.5], [128], n_rep=10)
    assert df["n_ok"].iloc[0] == 5
    nan = monte_carlo(lambda x: np.nan, [0.5], [128], n_rep=3)
    assert nan["n_ok"].iloc[0] == 0 and np.isnan(nan["mean"].iloc[0])


def test_stub_non_implemente_remonte():
    def stub(x):
        raise NotImplementedError

    with pytest.raises(NotImplementedError):
        monte_carlo(stub, [0.5], [64], n_rep=2)


def test_concat_de_plusieurs_resultats():
    a = monte_carlo(estimateur_a1_jouet, [0.5], [64], n_rep=3)
    b = monte_carlo(estimateur_a1_jouet, [0.6], [64], n_rep=3)
    assert len(pd.concat([a, b])) == 2


def test_summarize_ignore_les_nan():
    df = summarize({(0.5, 100): np.array([0.4, np.nan, 0.6])})
    assert df["n_ok"].iloc[0] == 2 and df["mean"].iloc[0] == pytest.approx(0.5)


def test_n_rep_invalide():
    with pytest.raises(ValueError):
        monte_carlo(estimateur_a1_jouet, [0.5], [64], n_rep=0)


def test_avec_les_estimateurs_du_contrat(monkeypatch):
    """Les estimateurs 1 à 4 de Mathias s'utilisent tels quels (ici mockés)."""
    monkeypatch.setattr(vd, "estimate_H_known_scale", lambda x, filt="a1": estimateur_a1_jouet(x))
    monkeypatch.setattr(
        vd, "estimate_H_C", lambda x, filt="a1", M=5, weighted=False: (estimateur_a1_jouet(x), 1.0)
    )
    estimateurs = {
        "1": lambda x: vd.estimate_H_known_scale(x, "a1"),
        "2": lambda x: vd.estimate_H_known_scale(x, "a2"),
        "3": lambda x: vd.estimate_H_C(x, "a1"),
        "4": lambda x: vd.estimate_H_C(x, "a1", weighted=True),
    }
    for fn in estimateurs.values():
        df = monte_carlo(fn, [0.6], [256], n_rep=20)
        assert abs(df["bias"].iloc[0]) < 0.05
