"""Tests de la phase « volatilité » (Rayan) : proxys de vol, méthode des moments, script.

Tout tourne sur des données synthétiques (pas besoin du terminal Bloomberg).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pi2.analysis.rough_vol import (
    estimate_h_moments,
    hurst_log_vol,
    lags_pour_fenetre,
    moments_empiriques,
    plot_moments,
)
from pi2.data.bloomberg import volatility_proxies
from pi2.data.volatility import build_vol_series, sauts_suspects
from pi2.estimators.benchmarks import resultat_gph, resultat_rs
from pi2.fbm.simulation import simulate_fbm

RACINE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_volatility", RACINE / "scripts" / "run_volatility.py")
run_vol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_vol)

SIGMA = 0.01  # vol journalière vraie des tests à vol constante


@pytest.fixture(scope="module")
def ohlc_vol_constante() -> pd.DataFrame:
    """Brownien intrajournalier (400 pas par jour) de vol journalière constante SIGMA."""
    df, _ = run_vol.simuler_ohlc(1500, 0.5, nu=0.0, sigma=SIGMA, pas=400, graine=11)
    return df


# ---------------------------------------------------------------------------
# build_vol_series
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "methode,attendu,tolerance",
    [
        ("rv", SIGMA, 0.03),
        ("abs", SIGMA * np.sqrt(2 / np.pi), 0.03),       # E|r| = sigma racine(2/pi)
        ("parkinson", SIGMA, 0.06),                      # range discrétisé : léger biais vers le bas
        ("gk", SIGMA, 0.06),
    ],
)
def test_vol_constante_retrouvee(ohlc_vol_constante, methode, attendu, tolerance):
    vol = build_vol_series(ohlc_vol_constante, methode, window=21, log=False)
    assert vol.median() == pytest.approx(attendu, rel=tolerance)


def test_rv_reprend_volatility_proxies_de_jennifer(ohlc_vol_constante):
    r = np.log(ohlc_vol_constante["PX_LAST"]).diff().iloc[1:]
    attendu = np.sqrt(volatility_proxies(r, window=21)["rv"].dropna() / 21)
    obtenu = build_vol_series(ohlc_vol_constante, "rv", window=21, log=False)
    pd.testing.assert_series_equal(obtenu, attendu, check_names=False)


def test_log_et_annualisation(ohlc_vol_constante):
    vol = build_vol_series(ohlc_vol_constante, "gk", window=5, log=False)
    log_vol = build_vol_series(ohlc_vol_constante, "gk", window=5, log=True)
    annuelle = build_vol_series(ohlc_vol_constante, "gk", window=5, log=False, annualize=True)
    np.testing.assert_allclose(np.exp(log_vol), vol)
    np.testing.assert_allclose(annuelle / vol, np.sqrt(252))
    assert log_vol.name == "log_vol_gk_5"


def test_pas_de_fenetre_incomplete_au_debut(ohlc_vol_constante):
    for methode in ("rv", "abs", "parkinson", "gk"):
        vol = build_vol_series(ohlc_vol_constante, methode, window=21)
        # 1er rendement = 2e jour, 1re fenêtre complète 20 jours plus tard
        decalage = 21 if methode in ("rv", "abs") else 20
        assert vol.index[0] == ohlc_vol_constante.index[decalage]


def test_colonnes_en_minuscules_et_series_acceptees(ohlc_vol_constante):
    minuscules = ohlc_vol_constante.rename(columns=str.lower)
    a = build_vol_series(ohlc_vol_constante, "parkinson", 5)
    b = build_vol_series(minuscules, "parkinson", 5)
    pd.testing.assert_series_equal(a, b)
    c = build_vol_series(ohlc_vol_constante["PX_LAST"], "rv", 5)
    pd.testing.assert_series_equal(c, build_vol_series(ohlc_vol_constante, "rv", 5))


def test_ohlc_absents_erreur_claire_ou_repli(ohlc_vol_constante):
    seul_last = ohlc_vol_constante[["PX_LAST"]]
    with pytest.raises(ValueError, match="PX_HIGH"):
        build_vol_series(seul_last, "parkinson")
    with pytest.raises(ValueError, match="PX_OPEN"):
        build_vol_series(ohlc_vol_constante.drop(columns="PX_OPEN"), "gk")
    with pytest.warns(RuntimeWarning, match="repli"):
        repli = build_vol_series(seul_last, "gk", fallback=True)
    pd.testing.assert_series_equal(repli, build_vol_series(seul_last, "rv"), check_names=False)


def test_log_filtre_les_vols_nulles():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prix = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300)))
    prix[100:110] = prix[99]                                 # prix figé 10 jours
    df = pd.DataFrame({"PX_LAST": prix}, index=dates)
    vol = build_vol_series(df, "abs", window=1, log=False)
    log_vol = build_vol_series(df, "abs", window=1, log=True)
    assert (vol == 0).sum() == 10
    assert len(log_vol) == len(vol) - 10 and np.isfinite(log_vol).all()


def test_prix_negatif_retire_avec_warning():
    # cas CL1 du 20/04/2020 (clôture à -37,63)
    dates = pd.bdate_range("2020-01-01", periods=200)
    prix = 50 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 200)))
    prix[80] = -37.63
    with pytest.warns(RuntimeWarning, match="prix <= 0"):
        vol = build_vol_series(pd.DataFrame({"PX_LAST": prix}, index=dates), "rv", 5)
    assert np.isfinite(vol).all() and dates[80] not in vol.index


def test_taux_en_variations():
    # un taux peut passer sous zéro (Bund 2016-2021) : "diff" ne prend pas de log
    dates = pd.bdate_range("2018-01-01", periods=400)
    taux = 0.5 + np.cumsum(np.random.default_rng(2).normal(0, 0.03, 400))
    assert (taux < 0).any()
    df = pd.DataFrame({"PX_LAST": taux, "PX_HIGH": taux + 0.02, "PX_LOW": taux - 0.02, "PX_OPEN": taux}, index=dates)
    rv = build_vol_series(df, "rv", 21, log=False, returns_kind="diff")
    assert rv.median() == pytest.approx(0.03, rel=0.15)
    park = build_vol_series(df, "parkinson", 1, log=False, returns_kind="diff")
    np.testing.assert_allclose(park, 0.04 / np.sqrt(4 * np.log(2)))


def test_saut_de_roll_detecte_et_retire(ohlc_vol_constante):
    df = ohlc_vol_constante.copy()
    df.iloc[700:] *= 1.15                               # roll : +15 % d'un coup (~ 14 sigma)
    r = np.log(df["PX_LAST"]).diff().dropna()
    sauts = sauts_suspects(r)
    assert sauts.sum() == 1 and r.index[sauts][0] == df.index[700]
    brut = build_vol_series(df, "rv", 21, log=False)
    corrige = build_vol_series(df, "rv", 21, log=False, jump_threshold=10)
    assert brut.max() > 2 * SIGMA
    assert corrige.max() < 1.5 * SIGMA


def test_ohlc_incoherents_ignores(ohlc_vol_constante):
    df = ohlc_vol_constante.copy()
    df.iloc[50, df.columns.get_loc("PX_HIGH")] = df["PX_LOW"].iloc[50] * 0.9   # H < L
    with pytest.warns(RuntimeWarning, match="incohérente"):
        vol = build_vol_series(df, "parkinson", 1)
    assert df.index[50] not in vol.index


@pytest.mark.parametrize("kwargs", [{"method": "ewma"}, {"method": "rv", "window": 0},
                                    {"method": "rv", "returns_kind": "pct"}])
def test_arguments_invalides(ohlc_vol_constante, kwargs):
    with pytest.raises(ValueError):
        build_vol_series(ohlc_vol_constante, **kwargs)


# ---------------------------------------------------------------------------
# méthode des moments
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("H", [0.1, 0.3])
def test_moments_retrouvent_H_d_un_fbm(H):
    # log-vol = fBm de H connu : la méthode des moments doit le retrouver à ± 0,05
    log_vol = np.log(0.01) + 0.3 * simulate_fbm(3000, H, seed=7) * 3000**H
    res = estimate_h_moments(log_vol)
    assert res["H"] == pytest.approx(H, abs=0.05)
    assert res["ci_low"] < res["H"] < res["ci_high"]


def test_moments_lineaires_en_q():
    res = estimate_h_moments(simulate_fbm(3000, 0.1, seed=3))
    assert res["r2_min"] > 0.95
    for q, zeta in res["zeta"].items():
        assert zeta == pytest.approx(q * res["H"], abs=0.03)


def test_moments_en_moyenne_sur_plusieurs_graines():
    h = [estimate_h_moments(simulate_fbm(2000, 0.1, seed=g))["H"] for g in range(10)]
    assert np.mean(h) == pytest.approx(0.1, abs=0.02)


def test_echelle_C_du_fbm():
    # E[(B(t+Δ) - B(t))²] = C² Δ^(2H) avec Δ en jours : C = 0,3 par construction
    log_vol = 0.3 * simulate_fbm(4000, 0.2, seed=5) * 4000**0.2
    res = estimate_h_moments(log_vol)
    assert res["C"] == pytest.approx(0.3, rel=0.15)


def test_tableau_des_moments():
    x = simulate_fbm(1000, 0.3, seed=1)
    table = moments_empiriques(x, q_list=(1, 2), lags=[1, 2, 4, 8])
    assert list(table.index) == [1, 2, 4, 8] and list(table.columns) == [1.0, 2.0]
    assert table.loc[2, 2.0] == pytest.approx(np.mean((x[2:] - x[:-2]) ** 2))


def test_retards_adaptes_a_la_fenetre():
    assert lags_pour_fenetre(1)[0] == 1 and lags_pour_fenetre(1)[-1] == 50
    assert lags_pour_fenetre(21)[0] == 21 and lags_pour_fenetre(21)[-1] == 84
    assert lags_pour_fenetre(63, n=1000)[-1] <= 100


@pytest.mark.parametrize("mauvais", [np.ones(500), np.arange(20.0), np.r_[np.nan, np.arange(200.0)]])
def test_moments_entrees_invalides(mauvais):
    with pytest.raises(ValueError):
        estimate_h_moments(mauvais)


def test_figure_des_moments(tmp_path):
    res = estimate_h_moments(simulate_fbm(1500, 0.1, seed=2))
    chemin = tmp_path / "rayan_moments_test.png"
    plot_moments(res, "test", chemin)
    assert chemin.exists() and chemin.stat().st_size > 0


# ---------------------------------------------------------------------------
# R/S et GPH au format estimate_hurst
# ---------------------------------------------------------------------------

def test_adaptateurs_rs_gph_format_commun():
    chemin = simulate_fbm(2001, 0.5, seed=4)
    for fn in (resultat_rs, resultat_gph):
        res = fn(chemin, input="path")
        assert set(res) == {"H", "C", "ci_low", "ci_high", "n"}
        assert res["n"] == 2000 and np.isnan(res["C"])
        assert res["ci_low"] < res["H"] < res["ci_high"]
        autre = fn(np.diff(chemin), input="increments")
        assert {k: res[k] for k in ("H", "ci_low", "ci_high", "n")} == {k: autre[k] for k in ("H", "ci_low", "ci_high", "n")}
    with pytest.raises(ValueError):
        resultat_gph(chemin, input="niveau")


def test_hurst_log_vol_trois_methodes():
    table = hurst_log_vol(simulate_fbm(2000, 0.1, seed=6))
    assert list(table["method"]) == ["moments", "rs", "gph"]
    assert table["H"].notna().all()
    assert table.loc[table["method"] == "moments", "H"].iloc[0] == pytest.approx(0.1, abs=0.05)


# ---------------------------------------------------------------------------
# chaîne complète sur données synthétiques
# ---------------------------------------------------------------------------

def test_vol_rugueuse_simulee_detectee_par_le_range_journalier():
    # modèle à vol rugueuse H = 0,1 : avec Garman-Klass journalier on trouve H < 0,5 nettement
    df, _ = run_vol.simuler_ohlc(2000, 0.1, nu=0.5, pas=50, graine=3)
    res = estimate_h_moments(build_vol_series(df, "gk", 1).to_numpy())
    assert res["H"] < 0.25


def test_lecture_ohlc_format_bloomberg(tmp_path):
    texte = (
        "Security;EURUSD Curncy\n"
        "Date;PX_LAST;PX_OPEN;PX_HIGH;PX_LOW\n"
        "02/01/2024;1,0941;1,1037;1,1046;1,0937\n"
        "03/01/2024;1,0923;1,0941;1,0956;1,0892\n"
        "04/01/2024;#N/A N/A;1,0923;1,0973;1,0913\n"
    )
    (tmp_path / "EURUSD_Curncy.csv").write_text(texte)
    chemin = run_vol.trouver_fichier("EURUSD", tmp_path, "EURUSD Curncy")
    df = run_vol.lire_ohlc(chemin)
    assert list(df.columns) == ["PX_LAST", "PX_OPEN", "PX_HIGH", "PX_LOW"]
    assert len(df) == 2 and df["PX_HIGH"].iloc[0] == pytest.approx(1.1046)
    assert df.index[1] == pd.Timestamp("2024-01-03")


def test_fichiers_bien_attribues(tmp_path):
    for nom in ("CL1_Comdty.csv", "C 1 Comdty.csv", "GC1.xlsx", "notes.md"):
        (tmp_path / nom).write_text("x")
    assert run_vol.trouver_fichier("C1", tmp_path, "C 1 Comdty").name == "C 1 Comdty.csv"
    assert run_vol.trouver_fichier("CL1", tmp_path, "CL1 Comdty").name == "CL1_Comdty.csv"
    assert run_vol.trouver_fichier("GC1", tmp_path, "GC1 Comdty").name == "GC1.xlsx"
    assert run_vol.trouver_fichier("NG1", tmp_path, "NG1 Comdty") is None


def test_script_en_mode_demo(tmp_path):
    sortie = tmp_path / "res.csv"
    table = run_vol.main(["--demo", "--demo-jours", "800", "--out", str(sortie), "--fig-dir", str(tmp_path / "fig")])
    contrat = ["asset", "series", "method", "H", "ci_low", "ci_high", "n", "start", "end"]
    assert list(pd.read_csv(sortie).columns[: len(contrat)]) == contrat
    assert set(table["asset"]) == {"EURUSD", "CL1", "UST10_YLD", "VIX", "SPX"}
    assert set(table["method"]) == {"moments", "rs", "gph"} and (table["series"] == "vol").all()
    # le taux n'a que PX_LAST : ni Parkinson ni Garman-Klass
    assert not table[(table["asset"] == "UST10_YLD") & table["vol_method"].isin(["parkinson", "gk"])].shape[0]
    assert (table.loc[table["asset"] == "CL1", "n_sauts"] == 1).all()
    for nom in ("h_par_methode", "moments_EURUSD", "logvol_CL1", "vix_vs_spx"):
        assert (tmp_path / "fig" / f"rayan_demo_{nom}.png").exists()
