"""Tests des estimateurs par variations discrètes (pi2.estimators.discrete_variations)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pi2.estimators.discrete_variations import (
    FILTERS,
    _poids,
    estimate_H_C,
    estimate_H_known_scale,
    pi0,
    s_n,
)
from pi2.fbm.simulation import simulate_fbm


def brownien(n: int, seed: int = 0) -> np.ndarray:
    """Brownien standard B(i/n), i = 0..n-1, sans passer par le module de simulation."""
    pas = np.random.default_rng(seed).standard_normal(n - 1) / np.sqrt(n)
    return np.concatenate([[0.0], np.cumsum(pas)])


# ---------------------------------------------------------------- S_N

def test_s_n_calcul_a_la_main():
    x = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    # a1 : différences 1, 2, 3, 4
    assert s_n(x, FILTERS["a1"]) == pytest.approx((1 + 4 + 9 + 16) / 4)
    # a2 : différences secondes toutes égales à 1 en valeur absolue
    assert s_n(x, FILTERS["a2"]) == pytest.approx(1.0)


def test_s_n_filtre_dilate():
    x = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    # a1 dilaté par 2 : x[i] - x[i-2] = 3, 5, 7
    assert s_n(x, FILTERS["a1"], m=2) == pytest.approx((9 + 25 + 49) / 3)
    # a2 dilaté par 2 : une seule valeur, -(10 - 2*3 + 0) = -4
    assert s_n(x, FILTERS["a2"], m=2) == pytest.approx(16.0)


@pytest.mark.parametrize("m", [0, -1, 1.5])
def test_s_n_dilatation_invalide(m):
    with pytest.raises(ValueError):
        s_n(np.arange(10.0), FILTERS["a1"], m=m)


def test_s_n_serie_trop_courte():
    with pytest.raises(ValueError):
        s_n(np.arange(4.0), FILTERS["a2"], m=2)


# ---------------------------------------------------------------- pi0

@pytest.mark.parametrize("H", [0.1, 0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("N", [10, 1000])
def test_pi0_formes_fermees(H, N):
    assert pi0(H, N, "a1") == pytest.approx(N ** (-2 * H))
    assert pi0(H, N, "a2") == pytest.approx(N ** (-2 * H) * (4 - 2 ** (2 * H)))


def test_pi0_brownien():
    assert pi0(0.5, 500, "a1") == pytest.approx(1 / 500)
    assert pi0(0.5, 500, "a2") == pytest.approx(2 / 500)


@pytest.mark.parametrize("H,N,filt", [(0.0, 10, "a1"), (1.0, 10, "a1"), (0.5, 0, "a1"), (0.5, 10, "a3")])
def test_pi0_parametres_invalides(H, N, filt):
    with pytest.raises(ValueError):
        pi0(H, N, filt)


# ---------------------------------------------------------------- estimateurs 1 et 2

@pytest.mark.parametrize("filt", ["a1", "a2"])
def test_echelle_connue_sur_brownien(filt):
    assert estimate_H_known_scale(brownien(5000), filt) == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("filt", ["a1", "a2"])
@pytest.mark.parametrize("H", [0.2, 0.5, 0.65])
def test_echelle_connue_sur_fbm(H, filt):
    x = simulate_fbm(4000, H, seed=1)
    assert estimate_H_known_scale(x, filt) == pytest.approx(H, abs=0.01)


@pytest.mark.parametrize("filt", ["a1", "a2"])
def test_echelle_connue_resout_l_equation(filt):
    x = simulate_fbm(1000, 0.4, seed=2)
    H = estimate_H_known_scale(x, filt)
    assert pi0(H, len(x), filt) == pytest.approx(s_n(x, FILTERS[filt]), rel=1e-8)


def test_a2_sans_solution_renvoie_nan():
    # échelle très grande : S_N dépasse le maximum de pi0 (qui vaut 3)
    with pytest.warns(RuntimeWarning, match="pas de solution"):
        assert np.isnan(estimate_H_known_scale(100 * brownien(500), "a2"))


def test_avertissement_a1_pres_de_trois_quarts():
    x = simulate_fbm(2000, 0.85, seed=3)
    with pytest.warns(RuntimeWarning, match="a2"):
        estimate_H_known_scale(x, "a1")
    with pytest.warns(RuntimeWarning, match="a2"):
        estimate_H_C(x, "a1")
    # a2 reste valide : pas d'avertissement
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estimate_H_known_scale(x, "a2")
        estimate_H_C(x, "a2")


# ---------------------------------------------------------------- estimateurs 3 et 4

@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("filt", ["a1", "a2"])
@pytest.mark.parametrize("H,C", [(0.2, 1.0), (0.5, 3.0), (0.65, 0.5)])
def test_regression_retrouve_H_et_C(H, C, filt, weighted):
    x = simulate_fbm(20_000, H, C=C, seed=4)
    H_hat, C_hat = estimate_H_C(x, filt, weighted=weighted)
    assert H_hat == pytest.approx(H, abs=0.025)
    # l'erreur sur C est amplifiée par N^(H_hat - H), d'où la tolérance plus large
    assert C_hat == pytest.approx(C, rel=0.2)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("filt", ["a1", "a2"])
def test_regression_invariante_par_changement_d_echelle(filt, weighted):
    x = simulate_fbm(1000, 0.4, seed=5)
    H, C = estimate_H_C(x, filt, weighted=weighted)
    H2, C2 = estimate_H_C(250 * x + 7, filt, weighted=weighted)
    assert H2 == pytest.approx(H)
    assert C2 == pytest.approx(250 * C)


def test_regression_deux_dilatations():
    x = simulate_fbm(1000, 0.4, seed=6)
    a = FILTERS["a1"]
    attendu = np.log(s_n(x, a, 2) / s_n(x, a, 1)) / (2 * np.log(2))
    # avec deux points la droite passe exactement par eux, pondérée ou non
    assert estimate_H_C(x, "a1", M=2)[0] == pytest.approx(attendu)
    assert estimate_H_C(x, "a1", M=2, weighted=True)[0] == pytest.approx(attendu)


def test_poids_brownien():
    # H = 0,5, a1 dilaté par m : rho(i) = 1 - |i|/m pour |i| < m, 0 au-delà
    attendu = [1 / (2 * sum((1 - abs(i) / m) ** 2 for i in range(-m + 1, m))) for m in (1, 2, 3)]
    np.testing.assert_allclose(_poids(0.5, FILTERS["a1"], 3), attendu)


def test_H_hors_domaine_donne_C_nan():
    # trajectoire presque lisse : la pente vaut environ 2H = 2
    x = np.linspace(0, 1, 500) + 1e-6 * brownien(500)
    with pytest.warns(RuntimeWarning, match="hors de"):
        H, C = estimate_H_C(x, "a1")
    assert H > 0.99 and np.isnan(C)


# ---------------------------------------------------------------- cas limites

ESTIMATEURS = [
    lambda x: estimate_H_known_scale(x, "a1"),
    lambda x: estimate_H_known_scale(x, "a2"),
    lambda x: estimate_H_C(x, "a1"),
    lambda x: estimate_H_C(x, "a2", weighted=True),
]


@pytest.mark.parametrize("estimateur", ESTIMATEURS)
@pytest.mark.parametrize(
    "x",
    [
        np.ones(100),
        np.array([1.0]),
        np.array([]),
        np.array([0.0, np.nan, 1.0, 2.0] * 10),
        np.array([0.0, np.inf, 1.0, 2.0] * 10),
        np.zeros((10, 2)),
    ],
    ids=["constante", "un_point", "vide", "nan", "inf", "2d"],
)
def test_entrees_invalides(estimateur, x):
    with pytest.raises(ValueError):
        estimateur(x)


def test_droite_filtree_par_a2():
    # les différences secondes d'une droite sont nulles : H n'est pas défini
    with pytest.raises(ValueError):
        estimate_H_C(np.linspace(0, 1, 100), "a2")


@pytest.mark.parametrize("filt,N", [("a1", 6), ("a2", 11)])
def test_regression_N_trop_petit(filt, N):
    with pytest.raises(ValueError):
        estimate_H_C(brownien(N), filt, M=5)


@pytest.mark.parametrize("M", [1, 2.5])
def test_regression_M_invalide(M):
    with pytest.raises(ValueError):
        estimate_H_C(brownien(100), "a1", M=M)


def test_filtre_inconnu():
    with pytest.raises(ValueError):
        estimate_H_known_scale(brownien(100), "a3")
    with pytest.raises(ValueError):
        estimate_H_C(brownien(100), "a3")
