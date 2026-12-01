"""Tests de la simulation du fBm par Wood-Chan (pi2.fbm.simulation)."""

from __future__ import annotations

import numpy as np
import pytest

from pi2.fbm.simulation import (
    autocovariance_fgn,
    simulate_fbm,
    simulate_fgn,
    valeurs_propres_circulantes,
)


def increments(n: int, H: float, C: float, n_traj: int) -> np.ndarray:
    """Matrice (n_traj, n-1) des incréments de n_traj trajectoires indépendantes."""
    return np.array([np.diff(simulate_fbm(n, H, C, seed=g)) for g in range(n_traj)])


def test_forme_et_depart_en_zero():
    x = simulate_fbm(500, 0.3, seed=1)
    assert x.shape == (500,)
    assert x[0] == 0.0
    assert np.all(np.isfinite(x))


def test_reproductible_avec_la_graine():
    np.testing.assert_array_equal(simulate_fbm(300, 0.7, seed=42), simulate_fbm(300, 0.7, seed=42))
    assert not np.allclose(simulate_fbm(300, 0.7, seed=1), simulate_fbm(300, 0.7, seed=2))


@pytest.mark.parametrize("H", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("C", [1.0, 2.5])
def test_variance_des_increments(H, C):
    # E[(B((i+1)/n) - B(i/n))^2] = C^2 n^(-2H)
    n = 512
    inc = increments(n, H, C, 400)
    rapport = np.mean(inc**2) / (C**2 * n ** (-2 * H))
    assert rapport == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("H", [0.2, 0.5, 0.8])
def test_variance_de_B1(H):
    # E[B(t)^2] = C^2 t^(2H) pour t = (n-1)/n : on teste le dernier point de la grille
    n = 256
    fin = np.array([simulate_fbm(n, H, seed=g)[-1] for g in range(3000)])
    assert np.mean(fin**2) == pytest.approx(((n - 1) / n) ** (2 * H), rel=0.08)


@pytest.mark.parametrize("H", [0.2, 0.5, 0.8])
def test_autocorrelation_des_increments(H):
    inc = increments(512, H, 1.0, 300)
    for k in (1, 2, 3):
        empirique = np.mean(inc[:, :-k] * inc[:, k:]) / np.mean(inc**2)
        assert empirique == pytest.approx(autocovariance_fgn(k, H), abs=0.02)


def test_cas_brownien_standard():
    # H = 1/2 : incréments indépendants de variance 1/n, gamma(k) = 0 pour k >= 1
    np.testing.assert_allclose(autocovariance_fgn(np.arange(1, 10), 0.5), 0.0, atol=1e-14)
    inc = increments(400, 0.5, 1.0, 300)
    assert np.mean(inc**2) * 400 == pytest.approx(1.0, abs=0.02)
    assert abs(np.mean(inc[:, :-1] * inc[:, 1:]) * 400) < 0.02


@pytest.mark.parametrize("H", [0.05, 0.3, 0.5, 0.7, 0.95])
@pytest.mark.parametrize("n_inc", [10, 100, 1000, 5000])
def test_valeurs_propres_positives(H, n_inc):
    # Craigmile (2003) : pour le fGn le plongement minimal est toujours semi-défini positif
    vp = valeurs_propres_circulantes(n_inc, H)
    assert vp.min() > -1e-10


def test_erreur_claire_si_valeurs_propres_negatives(monkeypatch):
    import pi2.fbm.simulation as sim

    monkeypatch.setattr(sim, "valeurs_propres_circulantes", lambda n, H, m=None: np.array([1.0, -0.5]))
    with pytest.raises(ValueError, match="valeur propre négative"):
        sim.simulate_fgn(10, 0.5, np.random.default_rng(0))


@pytest.mark.parametrize("args", [(100, 0.0), (100, 1.0), (100, -0.2), (0, 0.5)])
def test_parametres_invalides(args):
    with pytest.raises(ValueError):
        simulate_fbm(*args)


def test_C_negatif_refuse():
    with pytest.raises(ValueError):
        simulate_fbm(100, 0.5, C=-1.0)


def test_n_egal_un():
    np.testing.assert_array_equal(simulate_fbm(1, 0.4, seed=0), [0.0])
    assert simulate_fgn(0, 0.4, np.random.default_rng(0)).size == 0
