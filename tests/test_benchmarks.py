"""Tests des estimateurs de comparaison (R/S, Lo, GPH, DFA) et du script associé."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pi2.estimators.benchmarks import (
    LO_BORNES_95,
    gph_regression,
    hurst_dfa,
    hurst_gph,
    hurst_rs,
    lo_statistic,
)

RACINE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "compare_estimators", RACINE / "scripts" / "compare_estimators.py"
)
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

ESTIMATEURS = {
    "rs": hurst_rs,
    "lo": lambda x: hurst_rs(x, modified=True),
    "gph": hurst_gph,
    "dfa": hurst_dfa,
}


def bruit_fractionnaire(n: int, H: float, graine: int) -> np.ndarray:
    return np.diff(compare.fbm_secours(n + 1, H, seed=graine))


def ar1(n: int, phi: float, graine: int) -> np.ndarray:
    bruit = np.random.default_rng(graine).standard_normal(n)
    x = np.empty(n)
    x[0] = bruit[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + bruit[i]
    return x


@pytest.mark.parametrize("nom", list(ESTIMATEURS))
def test_bruit_blanc_proche_de_un_demi(nom):
    h = [ESTIMATEURS[nom](bruit_fractionnaire(2000, 0.5, g)) for g in range(20)]
    # le R/S a un biais positif connu sur petit échantillon, d'où la marge
    assert np.mean(h) == pytest.approx(0.5, abs=0.09)


@pytest.mark.parametrize("nom", list(ESTIMATEURS))
def test_les_estimateurs_ordonnent_les_H(nom):
    moyennes = [
        np.mean([ESTIMATEURS[nom](bruit_fractionnaire(1000, H, g)) for g in range(10)])
        for H in (0.2, 0.5, 0.8)
    ]
    # Lo avec q automatique écrase fortement les écarts (sa correction absorbe une
    # partie de la mémoire longue) : on lui demande seulement de garder l'ordre
    ecart = 0.0 if nom == "lo" else 0.1
    assert moyennes[0] + ecart < moyennes[1] < moyennes[2] - ecart


@pytest.mark.parametrize("nom", ["gph", "dfa"])
@pytest.mark.parametrize("H", [0.2, 0.8])
def test_gph_et_dfa_retrouvent_H(nom, H):
    h = [ESTIMATEURS[nom](bruit_fractionnaire(2000, H, g)) for g in range(20)]
    assert np.mean(h) == pytest.approx(H, abs=0.08)


@pytest.mark.parametrize("nom", list(ESTIMATEURS))
def test_invariance_par_translation_et_echelle(nom):
    x = bruit_fractionnaire(600, 0.7, 1)
    assert ESTIMATEURS[nom](3.0 + 0.01 * x) == pytest.approx(ESTIMATEURS[nom](x), abs=1e-8)


def test_lo_avec_q_nul_egale_rs_classique():
    x = ar1(1000, 0.4, 3)
    assert hurst_rs(x, modified=True, q=0) == pytest.approx(hurst_rs(x))


def test_lo_corrige_la_dependance_de_court_terme():
    series = [ar1(2000, 0.5, g) for g in range(10)]
    classique = np.mean([hurst_rs(x) for x in series])
    modifie = np.mean([hurst_rs(x, modified=True) for x in series])
    assert modifie < classique - 0.05


def test_statistique_de_lo_sur_un_bloc_calcule_a_la_main():
    x = np.random.default_rng(4).standard_normal(200)
    c = x - x.mean()
    cumul = np.cumsum(c)
    q = 2
    variance = np.mean(c**2) + sum(
        2 * (1 - j / (q + 1)) * np.sum(c[j:] * c[:-j]) / x.size for j in (1, 2)
    )
    attendu = (cumul.max() - cumul.min()) / np.sqrt(variance) / np.sqrt(x.size)
    v, q_utilise = lo_statistic(x, q=q)
    assert (v, q_utilise) == (pytest.approx(attendu), q)


def test_test_de_lo_detecte_la_memoire_longue():
    v_long = [lo_statistic(bruit_fractionnaire(2000, 0.85, g))[0] for g in range(10)]
    v_blanc = [lo_statistic(bruit_fractionnaire(2000, 0.5, g))[0] for g in range(10)]
    assert np.median(v_long) > LO_BORNES_95[1]
    assert LO_BORNES_95[0] < np.median(v_blanc) < LO_BORNES_95[1]


def test_ecart_type_gph_decroit_avec_le_nombre_de_frequences():
    x = bruit_fractionnaire(2000, 0.5, 0)
    assert gph_regression(x, 0.7)[1] < gph_regression(x, 0.5)[1]


@pytest.mark.parametrize("nom", list(ESTIMATEURS))
@pytest.mark.parametrize(
    "mauvaise_entree",
    [
        np.ones(500),                                   # constante
        np.arange(50.0),                                # trop courte
        np.r_[np.nan, np.arange(200.0)],                # NaN
        np.zeros((200, 2)),                             # pas 1D
    ],
)
def test_entrees_invalides(nom, mauvaise_entree):
    with pytest.raises(ValueError):
        ESTIMATEURS[nom](mauvaise_entree)


@pytest.mark.parametrize("q", [-1, 1.5])
def test_q_invalide(q):
    with pytest.raises(ValueError):
        hurst_rs(bruit_fractionnaire(500, 0.5, 0), modified=True, q=q)


@pytest.mark.parametrize("power", [0.0, 1.0, 0.1])
def test_power_invalide(power):
    with pytest.raises(ValueError):
        hurst_gph(bruit_fractionnaire(500, 0.5, 0), power=power)


def test_rendements_avec_beaucoup_de_zeros():
    # prix figés plusieurs jours : certains blocs sont constants
    x = np.random.default_rng(0).standard_normal(500)
    x[100:180] = 0.0
    for fn in ESTIMATEURS.values():
        assert np.isfinite(fn(x))


def test_fbm_de_secours():
    x = compare.fbm_secours(200, 0.3, seed=5)
    assert x.shape == (200,) and x[0] == 0
    np.testing.assert_array_equal(x, compare.fbm_secours(200, 0.3, seed=5))
    # E[(B(i/n) - B((i-1)/n))²] = n^(-2H)
    carres = [np.mean(np.diff(compare.fbm_secours(200, 0.3, seed=g)) ** 2) for g in range(200)]
    assert np.mean(carres) == pytest.approx(200 ** (-0.6), rel=0.05)


def test_comparaison_simulation_petit_cas():
    table = compare.comparer_simulation((0.5,), (256,), n_rep=3)
    assert set(compare.BENCHMARKS) <= set(table["methode"])
    assert {"H_true", "N", "mean", "bias", "std", "rmse"} <= set(table.columns)
    assert np.isfinite(table["rmse"]).all()


def test_estimateurs_de_mathias_ajoutes_des_qu_ils_existent(monkeypatch):
    # mock : on vérifie seulement le branchement, pas les valeurs
    monkeypatch.setattr(compare.vd, "estimate_H_known_scale", lambda x, filt="a1": 0.5)
    monkeypatch.setattr(
        compare.vd, "estimate_H_C", lambda x, filt="a1", M=5, weighted=False: (0.5, 1.0)
    )
    assert len(compare.estimateurs_variations(avec_echelle_connue=True)) == 4
    assert len(compare.estimateurs_variations(avec_echelle_connue=False)) == 2


def test_un_module_qui_plante_ne_bloque_pas_la_comparaison(monkeypatch):
    # ajouté à la relecture (Jennifer) : si l'estimateur d'un collègue existe mais
    # lève une autre erreur que NotImplementedError, on le saute au lieu de planter
    def plante(x, filt="a1", M=5, weighted=False):
        raise ValueError("N trop petit")

    monkeypatch.setattr(compare.vd, "estimate_H_known_scale", lambda x, filt="a1": 0.5)
    monkeypatch.setattr(compare.vd, "estimate_H_C", plante)
    methodes = compare.estimateurs_variations(avec_echelle_connue=True)
    assert set(methodes) == {"VD1 (a1, C=1)", "VD2 (a2, C=1)"}


def test_analyse_des_donnees_avec_chargeur_simule(monkeypatch, tmp_path):
    dates = pd.bdate_range("2015-01-01", periods=401)
    prix = pd.DataFrame(
        {"px_last": 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(0).standard_normal(401)))},
        index=dates,
    )
    r = np.log(prix["px_last"]).diff().iloc[1:]
    monkeypatch.setattr(compare.bloomberg, "load_bloomberg_csv", lambda p: prix)
    monkeypatch.setattr(compare.bloomberg, "compute_returns", lambda p, kind="log": r)
    monkeypatch.setattr(
        compare.bloomberg,
        "volatility_proxies",
        lambda s, window=20: pd.DataFrame({"abs_r": s.abs(), "r2": s**2}),
    )
    (tmp_path / "indice.csv").write_text("contenu ignoré par le mock")

    sortie = tmp_path / "rapport"
    _, table = compare.main(
        ["--raw", str(tmp_path), "--out", str(sortie), "--n-rep", "2", "--n-perm", "20"]
    )

    assert set(table["variable"]) == {"r", "abs_r", "r2"}
    assert table["p_value"].between(0, 1).all()
    assert (sortie / "comparaison_donnees.csv").exists()
    assert (sortie / "figures" / "rayan_comparaison_donnees.png").exists()


def test_variations_discretes_sur_increments_de_moyenne_non_nulle():
    """|z| d'un bruit blanc : H = 0,5 attendu, même si la moyenne de |z| n'est pas nulle."""
    from pi2.estimators.discrete_variations import estimate_H_C

    z = np.abs(np.random.default_rng(3).standard_normal(4000))
    for filt in ("a1", "a2"):
        h = compare._sur_increments(lambda x, f=filt: estimate_H_C(x, f)[0], z)
        assert abs(h - 0.5) < 0.05
