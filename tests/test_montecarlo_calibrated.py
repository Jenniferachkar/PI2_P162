"""Tests du Monte Carlo calibré, de l'effet simple/log et du H glissant (sans données réelles)."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pi2.analysis import montecarlo_calibrated as mcc
from pi2.analysis.rolling_hurst import bande_permutation, rolling_hurst, test_stabilite as stabilite
from pi2.data.volatility import build_vol_series
from pi2.fbm.simulation import simulate_fbm, simulate_fgn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_montecarlo_calibrated.py"


def _prix(n=700, sigma=0.01, seed=0):
    idx = pd.bdate_range("2018-01-01", periods=n + 1)
    return pd.Series(mcc.prix_simules(n, 0.5, sigma, np.random.default_rng(seed)), index=idx)


# --- Monte Carlo -----------------------------------------------------------

def test_mc_reproductible_et_independant_de_l_ordre():
    a = mcc.monte_carlo_calibre([300, 400], (0.3, 0.7), ("cv4", "gph"), n_rep=30, B=20, seed=1)
    b = mcc.monte_carlo_calibre([400, 300], (0.7, 0.3), ("cv4", "gph"), n_rep=30, B=20, seed=1)
    c = mcc.monte_carlo_calibre([300, 400], (0.3, 0.7), ("cv4", "gph"), n_rep=30, B=20, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["rmse"], c["rmse"])


def test_mc_meme_resultat_en_parallele():
    kw = dict(N_list=[300], H_list=(0.5,), methodes=("cv4",), n_rep=50, B=10)
    pd.testing.assert_frame_equal(mcc.monte_carlo_calibre(**kw), mcc.monte_carlo_calibre(**kw, n_jobs=2))


def test_mc_biais_faible_et_rmse_decroit_avec_N():
    d = mcc.monte_carlo_calibre([500, 4000], (0.3, 0.7), ("cv1", "cv4"), n_rep=60, B=50, n_ic=20)
    assert (d["bias"].abs() < 0.03).all()
    assert (d["n_ok"] == 60).all() and (d["n_ci"] == 20).all()
    r = d.pivot_table(index=["method", "H_true"], columns="N", values="rmse")
    assert (r[4000] < r[500]).all()
    np.testing.assert_allclose(d["rmse"] ** 2, d["bias"] ** 2 + d["std"] ** 2 * 59 / 60, rtol=1e-8)


def test_verdicts():
    base = dict(N=1000, H_true=0.5)
    mc = pd.DataFrame([
        dict(base, method="cv1", bias=0, rmse=0.001, coverage=0.95),
        dict(base, method="cv4", bias=0.01, rmse=0.03, coverage=0.92),
        dict(base, method="cv3", bias=0.01, rmse=0.03, coverage=0.60),
        dict(base, method="rs", bias=0.05, rmse=0.06, coverage=0.95),
    ])
    v = mcc.fiabilite(mc).set_index("method")["verdict"]
    assert v.to_dict() == {"cv1": "fBm seulement", "cv4": "fiable", "cv3": "H oui, IC non", "rs": "non fiable"}


# --- simple ou log ---------------------------------------------------------

def test_simple_vs_log_ecart_croit_avec_sigma():
    d = mcc.simple_vs_log((0.005, 0.04, 0.32), (0.5,), n=1000, methodes=("cv4",), n_rep=20).set_index("sigma")
    assert d["ecart_abs"].is_monotonic_increasing
    assert d.loc[0.005, "ecart_abs"] < 0.001
    assert d["H_log"].nunique() == 1 or np.ptp(d["H_log"]) < 1e-9  # H ne dépend pas de l'échelle


# --- cas particuliers des actifs -------------------------------------------

def test_taux_variation_en_points_de_base():
    p = pd.Series([2.0, 2.1, 2.05])
    np.testing.assert_allclose(mcc.rendements(p, "UST10_YLD", "simple"), [10, -5])
    np.testing.assert_allclose(mcc.rendements(p, "UST10_YLD", "log"), [10, -5])


def test_future_prix_negatif_et_saut_retires():
    p = _prix()
    p.iloc[300:] *= 1.5  # saut de roll
    p.iloc[100] = -37.0
    with pytest.warns(RuntimeWarning, match="prix <= 0"):
        r = mcc.rendements(p, "CL1", "log")
    assert len(r) == 700 - 2 and r.abs().max() < 0.1
    with pytest.warns(RuntimeWarning):
        s = mcc.rendements(p, "CL1", "simple")
    assert s.index.equals(r.index)
    # hors futures, un grand mouvement est conservé
    assert mcc.rendements(p.drop(p.index[100]), "BTC", "log").abs().max() > 0.3


def test_vol_identique_a_celle_de_rayan():
    p = _prix()
    r = mcc.rendements(p, "EURUSD", "log")
    attendu = build_vol_series(p.to_frame("PX_LAST"), "rv", 21)
    obtenu = mcc.vol_depuis_rendements(r)
    pd.testing.assert_series_equal(obtenu, attendu, check_names=False, check_freq=False, rtol=1e-6)


def test_chargement_priorite_bloomberg_puis_yahoo(tmp_path, monkeypatch):
    monkeypatch.setattr(mcc, "load_asset", None)
    with pytest.raises(FileNotFoundError):
        mcc.charger_actif("BTC", tmp_path)
    t = _prix().rename_axis("Date").to_frame("PX_LAST")
    t.to_csv(tmp_path / "BTC_yahoo.csv")
    assert mcc.charger_actif("BTC", tmp_path)[1] == "Yahoo"
    t.to_csv(tmp_path / "BTC.csv")
    df, source = mcc.charger_actif("BTC", tmp_path)
    assert source == "Bloomberg" and len(df) == len(t)


# --- H glissant ------------------------------------------------------------

@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
def test_rolling_reste_a_0_1_du_vrai_H(H):
    # Une fenêtre peut dépasser 0,1 par hasard (écart-type de cv4 : environ 0,03 à 1000 points).
    # On vérifie donc le taux sur 10 trajectoires : au moins 95 % des fenêtres (99,8 % mesuré).
    ecarts = np.concatenate([
        rolling_hurst(np.diff(simulate_fbm(4001, H, 1.0, g)), "cv4", window=1000, step=100, ci=False)["H"] - H
        for g in range(10)
    ])
    assert ecarts.size == 310
    assert np.mean(np.abs(ecarts) < 0.1) >= 0.95
    assert abs(ecarts.mean()) < 0.03


def test_rolling_dates_ic_et_mode_path():
    g = pd.Series(np.diff(simulate_fbm(701, 0.5, 1.0, 0)), index=pd.bdate_range("2020-01-01", periods=700))
    t = rolling_hurst(g, "cv4", window=500, step=100, B=30)
    assert list(t["start"]) == [g.index[i] for i in (0, 100, 200)]
    assert t["end"].iloc[0] == g.index[499]
    assert ((t["ci_low"] < t["ci_high"]) & (t["n"] == 500)).all()
    chemin = rolling_hurst(np.cumsum(g), "cv4", 500, 100, input="path", ci=False)
    np.testing.assert_allclose(chemin["H"], t["H"], atol=0.02)


def test_rolling_parametres_invalides():
    g = np.random.default_rng(0).standard_normal(300)
    for kw in (dict(window=50), dict(window=500), dict(window=200, step=0)):
        with pytest.raises(ValueError):
            rolling_hurst(g, **kw)


def test_stabilite_detecte_un_changement_de_H():
    rng = np.random.default_rng(0)
    constant = rng.standard_normal(2000)
    rupture = np.concatenate([simulate_fgn(1000, 0.3, rng), simulate_fgn(1000, 0.7, rng)])
    kw = dict(window=500, step=100, n_sim=60)
    assert stabilite(rupture, **kw)["p_value"] < 0.03
    assert stabilite(constant, **kw)["p_value"] > 0.05


def test_vol_21_jours_donne_un_demi_sans_aucune_memoire():
    r = pd.Series(np.random.default_rng(0).standard_normal(2500))
    bas, moyenne, haut = bande_permutation(r, mcc.vol_depuis_rendements, "cv4", "path", n_sim=30)
    assert bas < moyenne < haut and abs(moyenne - 0.5) < 0.05


# --- script ----------------------------------------------------------------

def test_script_complet_sur_csv_factices(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_mc_cal", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(mcc, "load_asset", None)
    monkeypatch.setattr(script, "N_REPLI", (300,))
    donnees = tmp_path / "raw"
    donnees.mkdir()
    _prix(600).rename_axis("Date").to_frame("PX_LAST").to_csv(donnees / "EURUSD.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = script.main(["--fast", "--n-rep", "3", "--jobs", "1", "--step", "100", "--B", "10",
                            "--donnees", str(donnees), "--sortie", str(tmp_path)])
    assert code == 0
    for f in ("results/alexis_mc_calibrated.csv", "results/alexis_fiabilite.csv", "results/alexis_simple_vs_log.csv",
              "results/alexis_rolling.csv", "results/alexis_stabilite.csv", "reports/figures/alexis_rmse_vs_N.png",
              "reports/figures/alexis_simple_vs_log_sim.png", "reports/figures/alexis_rolling_EURUSD.png"):
        assert (tmp_path / f).stat().st_size > 0
    r = pd.read_csv(tmp_path / "results/alexis_rolling.csv")
    assert {"asset", "series", "method", "H", "ci_low", "ci_high", "n", "start", "end"} <= set(r.columns)
