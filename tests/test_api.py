"""Tests de l'API estimate_hurst, des intervalles de confiance et de la sensibilité à M."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

from pi2.estimators import api, confidence, sensitivity
from pi2.estimators.api import METHODS, estimate_hurst
from pi2.fbm.simulation import simulate_fbm

N = 4096
CV = ("cv1", "cv2", "cv3", "cv4")


def fgn(H: float, n: int = N, seed: int = 0) -> np.ndarray:
    """Incréments d'un fBm de Hurst H sur la grille i/n (donc trajectoire B(i/n), C = 1)."""
    return np.diff(simulate_fbm(n + 1, H, seed=seed))


@pytest.fixture(autouse=True)
def sans_warning_c1():
    """cv1/cv2 avertissent toujours que C = 1 est supposé : on ne polluera pas les tests."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*suppose C = 1.*")
        yield


# ---------------------------------------------------------------- contrat

def test_signature_du_contrat():
    params = list(inspect.signature(estimate_hurst).parameters)
    assert params[:3] == ["x", "method", "input"]
    assert inspect.signature(estimate_hurst).parameters["input"].default == "increments"


@pytest.mark.parametrize("method", METHODS)
def test_format_du_resultat(method):
    r = estimate_hurst(fgn(0.5), method, B=50)
    assert set(r) == {"H", "C", "ci_low", "ci_high", "n"}
    assert r["n"] == N
    assert np.isfinite(r["H"])
    assert r["ci_low"] <= r["H"] <= r["ci_high"] or method in ("rs", "gph")
    assert r["ci_low"] < r["ci_high"]


def test_c_defini_seulement_pour_cv3_cv4():
    for m in METHODS:
        C = estimate_hurst(fgn(0.5), m, ci=False)["C"]
        assert np.isfinite(C) == (m in ("cv3", "cv4"))


def test_c_estime_proche_de_1_sur_fbm_unitaire():
    assert estimate_hurst(fgn(0.5), "cv3", ci=False)["C"] == pytest.approx(1.0, abs=0.25)


# ---------------------------------------------------------------- justesse (fGn simulé)

@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("method", CV)
def test_coeurjolly_a_moins_de_0_05_en_increments(H, method):
    r = estimate_hurst(fgn(H), method, input="increments", ci=False)
    assert r["H"] == pytest.approx(H, abs=0.05)


@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
def test_rs_et_gph_sont_plus_biaises_mais_raisonnables(H):
    """R/S et GPH n'atteignent pas ±0,05 (biais et variance connus, voir benchmarks.py) : ±0,15."""
    for m in ("rs", "gph"):
        assert estimate_hurst(fgn(H), m, ci=False)["H"] == pytest.approx(H, abs=0.15)


@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("method", METHODS)
def test_path_egal_increments_sans_centrage(H, method):
    """Le même fBm passé en trajectoire ou en incréments (non centrés) : résultat identique."""
    g = fgn(H)
    chemin = np.concatenate([[0.0], np.cumsum(g)])
    a = estimate_hurst(g, method, input="increments", center=False, ci=False)
    b = estimate_hurst(chemin, method, input="path", ci=False)
    assert a["H"] == pytest.approx(b["H"], abs=1e-9)


@pytest.mark.parametrize("method", ("cv3", "cv4"))
def test_path_et_increments_centres_proches(method):
    """Avec le centrage par défaut, la différence ne vient que de la moyenne des incréments."""
    g = fgn(0.7)
    chemin = np.concatenate([[0.0], np.cumsum(g)])
    a = estimate_hurst(g, method, ci=False)["H"]
    b = estimate_hurst(chemin, method, input="path", ci=False)["H"]
    assert a == pytest.approx(b, abs=0.01)


def test_cv3_ne_depend_pas_de_l_echelle_des_donnees():
    """cv3 ne dépend que des rapports S_N(a^m) : un rendement multiplié par 1e-3 donne le même H."""
    g = fgn(0.6)
    assert estimate_hurst(1e-3 * g, "cv3", ci=False)["H"] == pytest.approx(
        estimate_hurst(g, "cv3", ci=False)["H"], abs=1e-9
    )


def test_cv1_depend_de_l_echelle_et_previent():
    """cv1 suppose C = 1 : sur des incréments d'échelle différente, H est faux, avec un warning."""
    g = np.random.default_rng(0).standard_normal(N)  # variance 1 par pas, pas du type B(i/N)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        H = estimate_hurst(g, "cv1", ci=False)["H"]
    assert any("C = 1" in str(x.message) for x in w)
    assert abs(H - 0.5) > 0.3


def test_tendance_dans_les_increments_cv4_robuste_et_centrage_utile():
    g = fgn(0.5) + 0.05 / N  # moyenne non nulle
    sans = estimate_hurst(g, "cv3", center=False, ci=False)["H"]
    avec = estimate_hurst(g, "cv3", center=True, ci=False)["H"]
    assert abs(avec - 0.5) <= abs(sans - 0.5) + 1e-9


# ---------------------------------------------------------------- intervalles de confiance

@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("method", ("cv3", "cv4"))
def test_couverture_empirique_bootstrap(H, method):
    """IC à 95 % : sur 40 fBm (N = 1024), il couvre la vraie valeur au moins 75 % du temps.

    Un seul tirage ne prouve rien (un IC à 95 % rate 1 fois sur 20) : on teste le taux.
    Le seuil est volontairement en dessous de 95 % : le bootstrap par blocs sous-couvre un peu.
    """
    ok = 0
    for s in range(40):
        r = estimate_hurst(fgn(H, n=1024, seed=100 + s), method, B=100, seed=s)
        ok += r["ci_low"] <= H <= r["ci_high"]
    assert ok / 40 >= 0.75


@pytest.mark.parametrize("method", ("cv1", "cv2"))
@pytest.mark.parametrize("H", [0.3, 0.5])
def test_couverture_empirique_asymptotique(H, method):
    ok = 0
    for s in range(60):
        r = estimate_hurst(fgn(H, n=1024, seed=200 + s), method)
        ok += r["ci_low"] <= H <= r["ci_high"]
    assert ok / 60 >= 0.85


def test_ic_bootstrap_raisonnable_sur_un_exemple():
    r = estimate_hurst(fgn(0.5, seed=11), "cv3", B=200)
    assert r["ci_high"] - r["ci_low"] < 0.2
    assert r["ci_low"] < r["H"] < r["ci_high"]


def test_ic_plus_etroit_avec_plus_de_donnees():
    petit = estimate_hurst(fgn(0.5, n=512), "cv3", B=100)
    grand = estimate_hurst(fgn(0.5, n=8192), "cv3", B=100)
    assert grand["ci_high"] - grand["ci_low"] < petit["ci_high"] - petit["ci_low"]


def test_ic_reproductible_avec_graine_fixe():
    g = fgn(0.5)
    a = estimate_hurst(g, "rs", B=60, seed=3)
    b = estimate_hurst(g, "rs", B=60, seed=3)
    c = estimate_hurst(g, "rs", B=60, seed=4)
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])
    assert (a["ci_low"], a["ci_high"]) != (c["ci_low"], c["ci_high"])


def test_ci_false_ne_calcule_pas_l_intervalle():
    r = estimate_hurst(fgn(0.5), "cv3", ci=False)
    assert np.isnan(r["ci_low"]) and np.isnan(r["ci_high"])


def test_niveau_plus_haut_donne_un_ic_plus_large():
    g = fgn(0.5)
    a = estimate_hurst(g, "cv3", B=200, level=0.80)
    b = estimate_hurst(g, "cv3", B=200, level=0.99)
    assert b["ci_high"] - b["ci_low"] > a["ci_high"] - a["ci_low"]


def test_asymptotique_refuse_pour_cv3():
    with pytest.raises(ValueError, match="cv1 et cv2"):
        estimate_hurst(fgn(0.5), "cv3", ci_method="asymptotic")


def test_blocs_mobiles():
    g = np.arange(100.0)
    rng = np.random.default_rng(0)
    r = confidence.moving_block_resample(g, 10, rng)
    assert r.size == 100
    # chaque bloc de 10 valeurs est constitué de valeurs consécutives
    assert np.all(np.diff(r.reshape(10, 10), axis=1) == 1)
    assert confidence.moving_block_resample(g, 7, rng).size == 100  # troncature
    with pytest.raises(ValueError):
        confidence.moving_block_resample(g, 0, rng)
    with pytest.raises(ValueError):
        confidence.moving_block_resample(g, 101, rng)


def test_bootstrap_ci_estimateur_qui_echoue_donne_nan_avec_warning():
    def toujours_nan(_):
        return float("nan")

    with pytest.warns(RuntimeWarning, match="réplications valides"):
        bas, haut = confidence.bootstrap_ci(toujours_nan, np.arange(200.0), B=20)
    assert np.isnan(bas) and np.isnan(haut)


def test_bootstrap_ci_valide_les_parametres():
    with pytest.raises(ValueError):
        confidence.bootstrap_ci(np.mean, np.arange(50.0), level=1.5)
    with pytest.raises(ValueError):
        confidence.bootstrap_ci(np.mean, np.arange(50.0), B=1)


def test_taille_bloc_defaut():
    assert confidence.taille_bloc_defaut(4096) == 64
    assert confidence.taille_bloc_defaut(10) == 5
    assert confidence.taille_bloc_defaut(6) == 3


# ---------------------------------------------------------------- données manquantes et erreurs

def test_nan_retires_en_increments_avec_warning():
    g = fgn(0.5)
    g[[5, 100, 2000]] = np.nan
    with pytest.warns(RuntimeWarning, match="NaN retirés"):
        r = estimate_hurst(g, "cv3", ci=False)
    assert r["n"] == N - 3


def test_nan_de_debut_de_trajectoire_retires():
    chemin = np.concatenate([[0.0], np.cumsum(fgn(0.5))])
    chemin[:20] = np.nan  # typique d'une vol glissante
    with pytest.warns(RuntimeWarning, match="début ou à la fin"):
        r = estimate_hurst(chemin, "cv3", input="path", ci=False)
    assert r["n"] == chemin.size - 20


def test_nan_au_milieu_d_une_trajectoire_leve():
    chemin = np.concatenate([[0.0], np.cumsum(fgn(0.5))])
    chemin[500] = np.nan
    with pytest.raises(ValueError, match="milieu"):
        estimate_hurst(chemin, "cv3", input="path")


@pytest.mark.parametrize("mauvais", [np.full(300, np.nan), np.ones(300), np.r_[np.ones(299), np.inf]])
def test_series_inutilisables(mauvais):
    with pytest.raises(ValueError):
        estimate_hurst(mauvais, "cv3")


def test_serie_trop_courte():
    with pytest.raises(ValueError, match="trop courte"):
        estimate_hurst(np.random.default_rng(0).standard_normal(50), "cv3")


def test_entrees_invalides():
    g = fgn(0.5)
    with pytest.raises(ValueError, match="méthode inconnue"):
        estimate_hurst(g, "dfa")
    with pytest.raises(ValueError, match="input inconnu"):
        estimate_hurst(g, "cv3", input="prices")
    with pytest.raises(ValueError, match="1D"):
        estimate_hurst(np.ones((10, 10)), "cv3")
    with pytest.raises(ValueError, match="ci_method"):
        estimate_hurst(g, "cv3", ci_method="magique")


def test_parametres_passes_a_l_estimateur_sous_jacent():
    g = fgn(0.5)
    a = estimate_hurst(g, "cv3", M=3, ci=False)["H"]
    b = estimate_hurst(g, "cv3", M=8, ci=False)["H"]
    assert a != b
    rs = estimate_hurst(g, "rs", ci=False)["H"]
    lo = estimate_hurst(g, "rs", modified=True, q=5, ci=False)["H"]
    assert rs != lo
    assert estimate_hurst(g, "gph", power=0.4, ci=False)["H"] != estimate_hurst(g, "gph", ci=False)["H"]


def test_methodes_exposees():
    assert METHODS == ("cv1", "cv2", "cv3", "cv4", "rs", "gph")
    assert api.hurst_rs is not None and api.hurst_gph is not None


# ---------------------------------------------------------------- sensibilité à M

def test_sensitivity_M_forme_et_valeurs():
    df = sensitivity.sensitivity_M(fgn(0.5, n=2000))
    assert list(df.columns) == ["M", "filt", "method", "H", "C"]
    assert len(df) == 2 * 9
    assert sorted(df["M"].unique()) == list(range(2, 11))
    assert df["H"].between(0.4, 0.6).all()


def test_sensitivity_M_accepte_path_et_un_seul_filtre():
    chemin = simulate_fbm(2000, 0.7, seed=2)
    df = sensitivity.sensitivity_M(chemin, input="path", filters=("a2",), Ms=[3, 5])
    assert list(df["method"]) == ["cv4", "cv4"]
    assert df["H"].between(0.6, 0.8).all()


def test_sensitivity_M_trop_grand_donne_nan_sans_exception():
    df = sensitivity.sensitivity_M(fgn(0.5, n=150), Ms=[2, 200])
    assert df.loc[df["M"] == 200, "H"].isna().all()
    assert df.loc[df["M"] == 2, "H"].notna().all()


def test_figure_sensibilite(tmp_path):
    res = {"fBm": sensitivity.sensitivity_M(fgn(0.5, n=1000))}
    chemin = sensitivity.plot_sensitivity_M(res, tmp_path / "f.png", {"fBm": 0.5})
    assert chemin.exists() and chemin.stat().st_size > 1000
