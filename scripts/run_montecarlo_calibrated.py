"""Monte Carlo calibré, effet simple / log et H glissant par actif.

Responsable : Alexis.

Utilisation (depuis la racine du dépôt) :
    python scripts/run_montecarlo_calibrated.py --yahoo       # télécharge les données gratuites
    python scripts/run_montecarlo_calibrated.py               # les trois étapes (15 à 25 min)
    python scripts/run_montecarlo_calibrated.py --fast        # 50 trajectoires, quelques minutes
    python scripts/run_montecarlo_calibrated.py --etapes rolling

Données : load_asset (Jennifer) si disponible, sinon data/raw/<actif>.csv (Bloomberg),
sinon data/raw/<actif>_yahoo.csv. Sans aucune donnée : Monte Carlo sur N = 1000, 2500,
3650, 5000, et pas d'étape rolling. data/raw est ignoré par git.

Sorties (avec --fast : dans un dossier temporaire, pour ne pas écraser les vrais résultats) :
    results/alexis_mc_calibrated.csv, alexis_fiabilite.csv, alexis_simple_vs_log.csv,
    alexis_rolling.csv, alexis_stabilite.csv
    reports/figures/alexis_rmse_vs_N.png, alexis_simple_vs_log_sim.png, alexis_rolling_<actif>.png
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "scripts"))

from pi2.analysis.montecarlo_calibrated import (  # noqa: E402
    ACTIFS, N_REPLI, RMSE_MAX, charger_actif, fiabilite, monte_carlo_calibre,
    series_actif, simple_vs_log, vol_depuis_rendements,
)
from pi2.analysis.rolling_hurst import bande_permutation, rolling_hurst, test_stabilite  # noqa: E402
from pi2.estimators.api import estimate_hurst  # noqa: E402

ETAPES = ("mc", "simple_log", "rolling")
METHODES_ROLLING = ("cv3", "cv4")
# XAU (or spot) n'existe pas sur Yahoo : GC1 en tient lieu
TICKERS_YAHOO = {
    "EURUSD": "EURUSD=X", "GC1": "GC=F", "UST10_FUT": "ZN=F", "UST10_YLD": "^TNX",
    "BTC": "BTC-USD", "VIX": "^VIX", "CL1": "CL=F", "NG1": "NG=F", "HG1": "HG=F", "C1": "ZC=F",
}
CRISES = {"Covid (fév.-juin 2020)": ("2020-02-20", "2020-06-30"),
          "Ukraine, taux (fév.-oct. 2022)": ("2022-02-24", "2022-10-31")}
BLEU, ORANGE, VERT, JAUNE = "#257de0", "#f47230", "#00b894", "#f2a600"
ENCRE, GRIS = "#191919", "#666666"
RAMPE_H = {0.1: "#9cc4f3", 0.3: "#5b9fe8", 0.5: "#1f66b8", 0.7: "#0d3563"}


# ---------------------------------------------------------------------------
# données
# ---------------------------------------------------------------------------

def telecharger_yahoo(dossier: Path) -> None:
    """Écrit data/raw/<actif>_yahoo.csv avec les fonctions de scripts/download_free_data.py."""
    from download_free_data import ecrire_format_bloomberg, telecharger

    dossier.mkdir(parents=True, exist_ok=True)
    for actif, ticker in TICKERS_YAHOO.items():
        try:
            lignes = telecharger(ticker, "10y")
        except Exception as e:  # pas de réseau, ticker changé : on passe au suivant
            print(f"[ERREUR] {ticker} : {e}")
            continue
        ecrire_format_bloomberg(dossier / f"{actif}_yahoo.csv", ticker, lignes)
        print(f"[ok] {ticker} -> {actif}_yahoo.csv ({len(lignes)} jours)")
        time.sleep(0.5)


def charger_tout(dossier: Path) -> dict[str, tuple[pd.DataFrame, str]]:
    actifs = {}
    for a in ACTIFS:
        try:
            actifs[a] = charger_actif(a, dossier)
        except FileNotFoundError:
            print(f"[{a}] pas de données : actif ignoré")
    return actifs


# ---------------------------------------------------------------------------
# étape 1 : Monte Carlo calibré
# ---------------------------------------------------------------------------

def etape_mc(actifs: dict, res: Path, fig: Path, n_rep: int, B: int, jobs: int) -> None:
    # N réel de chaque actif, arrondi à 50 près (moins de 1 % d'écart sur le RMSE)
    n_reel = {a: len(series_actif(df, a)["log"][0]) for a, (df, _) in actifs.items()}
    n_mc = {a: int(50 * round(n / 50)) for a, n in n_reel.items()}
    mc = monte_carlo_calibre(sorted(set(N_REPLI) | set(n_mc.values())), n_rep=n_rep, B=B, n_jobs=jobs)
    mc.to_csv(res / "alexis_mc_calibrated.csv", index=False, float_format="%.5f")
    f = fiabilite(mc)
    par_actif = [dict(asset=a, source=actifs[a][1], n_reel=n_reel[a], **ligne)
                 for a in n_mc for ligne in f[f["N"] == n_mc[a]].to_dict("records")]
    generique = [dict(asset="", source="", n_reel=np.nan, **ligne)
                 for ligne in f[f["N"].isin(N_REPLI)].to_dict("records")]
    pd.DataFrame(par_actif + generique).to_csv(res / "alexis_fiabilite.csv", index=False, float_format="%.4f")
    print(f.pivot(index="method", columns="N", values="verdict").to_string())
    figure_rmse(mc, fig / "alexis_rmse_vs_N.png")


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(colors=GRIS, labelsize=8)


def figure_rmse(mc: pd.DataFrame, chemin: Path) -> None:
    """Un panneau par méthode, une courbe par H (axes communs, échelles log)."""
    noms = {"cv1": "cv1 (C connu, fBm seulement)", "cv2": "cv2 (C connu, fBm seulement)",
            "cv3": "cv3 (filtre a1)", "cv4": "cv4 (filtre a2)", "rs": "R/S", "gph": "GPH"}
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    ns = sorted(mc["N"].unique())
    for ax, (m, nom) in zip(axes.flat, noms.items()):
        for H, d in mc[mc["method"] == m].groupby("H_true"):
            ax.plot(d["N"], d["rmse"], "-o", color=RAMPE_H.get(H, BLEU), lw=2, ms=4.5, label=f"H = {H:g}")
        ax.axhline(RMSE_MAX, color=GRIS, lw=1, ls="--")
        ax.set(xscale="log", yscale="log")
        ax.set_title(nom, fontsize=10, color=ENCRE, loc="left")
        _style(ax)
    axes[0, 0].text(ns[0], RMSE_MAX * 1.1, "seuil 0,05", fontsize=8, color=GRIS)
    reperes = [n for n in N_REPLI]
    for ax in axes[1]:
        ax.set_xticks(reperes, [str(n) for n in reperes])
        ax.minorticks_off()
        ax.set_xlabel("N (nombre de rendements)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE de H", fontsize=9)
    axes[0, 2].legend(fontsize=8, frameon=False, loc="lower left")
    figure.suptitle(f"RMSE selon la taille de la série, fBm simulé ({mc['n_rep'].iloc[0]} trajectoires)",
                    fontsize=11, color=ENCRE)
    figure.tight_layout()
    figure.savefig(chemin, dpi=140)
    plt.close(figure)


# ---------------------------------------------------------------------------
# étape 2 : simple ou log
# ---------------------------------------------------------------------------

def etape_simple_log(res: Path, fig: Path, n_rep: int, jobs: int) -> None:
    d = simple_vs_log(n_rep=n_rep, n_jobs=jobs)
    d.to_csv(res / "alexis_simple_vs_log.csv", index=False, float_format="%.6f")
    print(d.pivot_table(index=["H_true", "method"], columns="sigma", values="ecart_abs").round(5).to_string())
    noms = {"cv3": ("cv3", BLEU, "o"), "cv4": ("cv4", ORANGE, "s"), "rs": ("R/S", VERT, "^"), "gph": ("GPH", JAUNE, "D")}
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, (H, dh) in zip(axes, d.groupby("H_true")):
        ax.axvspan(0.005, 0.04, color="#f0f0f0", zorder=0)
        for m, (nom, couleur, marque) in noms.items():
            x = dh[dh["method"] == m].sort_values("sigma")
            ax.plot(x["sigma"], x["ecart_abs"], "-", marker=marque, color=couleur, lw=2, ms=5, label=nom)
        ax.axhline(0.01, color=GRIS, lw=1, ls="--")
        ax.set(xscale="log", yscale="log")
        ax.set_xticks([0.005, 0.02, 0.08, 0.32])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.minorticks_off()
        ax.set_xlabel("volatilité journalière σ", fontsize=9)
        ax.set_title(f"H = {H:g}", fontsize=10, loc="left", color=ENCRE)
        _style(ax)
    axes[0].set_ylabel("écart absolu moyen |H simple − H log|", fontsize=9)
    axes[0].text(0.0052, 0.0112, "visible au-delà de 0,01", fontsize=8, color=GRIS)
    axes[0].text(0.0052, axes[0].get_ylim()[0] * 1.3, "EURUSD (0,5 %) à BTC (4 %)", fontsize=8, color=GRIS)
    axes[2].legend(fontsize=8, frameon=False, loc="lower right")
    figure.suptitle(f"Rendement simple ou log : prix simulés P = P0·exp(σ·B_H), N = {d['n'].iloc[0]}, "
                    f"{n_rep} trajectoires", fontsize=11, color=ENCRE)
    figure.tight_layout()
    figure.savefig(fig / "alexis_simple_vs_log_sim.png", dpi=140)
    plt.close(figure)


# ---------------------------------------------------------------------------
# étape 3 : H glissant
# ---------------------------------------------------------------------------

def analyser_actif(tache: tuple) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Rolling et stabilité d'un actif (exécuté dans un processus)."""
    asset, df, source, window, step, B, n_sim, retirer_sauts = tache
    warnings.simplefilter("ignore")
    series = series_actif(df, asset, retirer_sauts)
    avec_sauts = series_actif(df, asset, False)
    r_log = series["log"][0]
    n_prix_positifs = int((df["PX_LAST"].dropna() > 0).sum()) if ACTIFS[asset] != "taux" else df["PX_LAST"].count()
    n_sauts = n_prix_positifs - 1 - len(r_log)
    morceaux, bilan = [], []
    for nom, (s, mode) in series.items():
        for m in METHODES_ROLLING:
            t = rolling_hurst(s, m, window, step, mode, B=B)
            t.insert(0, "asset", asset)
            t.insert(1, "series", nom)
            t.insert(2, "method", m)
            t["source"] = source
            morceaux.append(t)
            g = estimate_hurst(s.to_numpy(), m, input=mode, B=B)
            ligne = {
                "asset": asset, "series": nom, "method": m, "H": g["H"], "ci_low": g["ci_low"],
                "ci_high": g["ci_high"], "n": g["n"], "start": s.index[0].date(), "end": s.index[-1].date(),
                "source": source, "n_sauts_retires": n_sauts, "sigma_jour": r_log.std(),
                "H_min": t["H"].min(), "H_max": t["H"].max(), "H_std": t["H"].std(),
                "largeur_ic": (t["ci_high"] - t["ci_low"]).mean(),
                "part_hors_ic": ((t["ci_low"] > g["H"]) | (t["ci_high"] < g["H"])).mean(),
                "H_sauts_gardes": estimate_hurst(avec_sauts[nom][0].to_numpy(), m, input=mode, ci=False)["H"],
            }
            if nom == "log":  # "simple" donne le même résultat à 0,01 près
                e = test_stabilite(s, m, window, step, n_sim)
                ligne |= {"H_std_ref": e["std_ref"], "H_std_ref_q95": e["std_ref_q95"], "p_stabilite": e["p_value"]}
            elif nom == "abs_r" or (nom == "vol" and ACTIFS[asset] != "vol"):
                f = vol_depuis_rendements if nom == "vol" else pd.Series.abs
                bas, moy, haut = bande_permutation(r_log, f, m, mode, n_sim)
                ligne |= {"perm_low": bas, "perm_mean": moy, "perm_high": haut}
            bilan.append(ligne)
    # mémoire longue de |r| : GPH regarde les basses fréquences ; cv4 (filtre a2, échelles 1 à 5
    # jours) y est presque aveugle. Série entière seulement : trop dispersé sur 500 points.
    s = series["abs_r"][0]
    g = estimate_hurst(s.to_numpy(), "gph", B=B)
    bas, moy, haut = bande_permutation(r_log, pd.Series.abs, "gph", "increments", n_sim)
    bilan.append({
        "asset": asset, "series": "abs_r", "method": "gph", "H": g["H"], "ci_low": g["ci_low"],
        "ci_high": g["ci_high"], "n": g["n"], "start": s.index[0].date(), "end": s.index[-1].date(),
        "source": source, "n_sauts_retires": n_sauts, "sigma_jour": r_log.std(),
        "H_sauts_gardes": estimate_hurst(avec_sauts["abs_r"][0].to_numpy(), "gph", ci=False)["H"],
        "perm_low": bas, "perm_mean": moy, "perm_high": haut,
    })
    return asset, pd.concat(morceaux, ignore_index=True), pd.DataFrame(bilan)


def figure_rolling(asset: str, t: pd.DataFrame, b: pd.DataFrame, window: int, chemin: Path) -> None:
    """Trois panneaux (log-rendement, vol, |r|), cv4 avec son IC et cv3 en comparaison."""
    source = t["source"].iloc[0]
    titres = {"log": "Variation du taux" if ACTIFS[asset] == "taux" else "Log-rendement (le rendement simple se superpose)",
              "vol": "Log-niveau du VIX" if ACTIFS[asset] == "vol" else "Log-volatilité (rv 21 jours)",
              "abs_r": "|rendement|"}
    figure, axes = plt.subplots(3, 1, figsize=(10, 8.6), sharex=True, sharey=True)
    for ax, (nom, titre) in zip(axes, titres.items()):
        for debut, fin in CRISES.values():
            ax.axvspan(pd.Timestamp(debut), pd.Timestamp(fin), color="#e4e4e4", lw=0, zorder=0)
        c4, c3 = (t[(t["series"] == nom) & (t["method"] == m)] for m in ("cv4", "cv3"))
        ax.fill_between(c4["end"], c4["ci_low"], c4["ci_high"], color=BLEU, alpha=0.18, lw=0, label="IC à 95 % (cv4)")
        ax.plot(c4["end"], c4["H"], color=BLEU, lw=2, label="cv4")
        ax.plot(c3["end"], c3["H"], color=ORANGE, lw=1.6, ls="--", label="cv3")
        ax.axhline(0.5, color=GRIS, lw=1, ls=":")
        ligne = b[(b["series"] == nom) & (b["method"] == "cv4")].iloc[0]
        if nom == "vol" and np.isfinite(ligne.get("perm_mean", np.nan)):
            ax.axhspan(ligne["perm_low"], ligne["perm_high"], color=VERT, alpha=0.25, lw=0,
                       label="série entière, jours mélangés (cv4)")
        ax.set_title(titre, fontsize=10, loc="left", color=ENCRE)
        ax.set_ylabel("H", fontsize=9)
        ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper right")
        _style(ax)
    bas, haut = axes[0].get_ylim()
    axes[0].set_ylim(bas, haut + 0.18 * (haut - bas))  # place pour les légendes
    for nom, (debut, _) in CRISES.items():
        axes[0].annotate(nom, (pd.Timestamp(debut), 0.02), xycoords=("data", "axes fraction"),
                         fontsize=8, color=GRIS, xytext=(2, 0), textcoords="offset points")
    axes[-1].set_xlabel(f"date de fin de la fenêtre ({window} jours de cotation)", fontsize=9)
    figure.suptitle(f"{asset} : H sur fenêtre glissante (données {source})", fontsize=11, color=ENCRE)
    figure.tight_layout()
    figure.savefig(chemin, dpi=130)
    plt.close(figure)


def etape_rolling(actifs: dict, res: Path, fig: Path, args, jobs: int) -> None:
    if not actifs:
        print("rolling : aucune donnée dans data/raw (essayer --yahoo), étape sautée")
        return
    taches = [(a, df, src, args.window, args.step, args.B, 50 if args.fast else 500, not args.garder_sauts)
              for a, (df, src) in actifs.items()]
    if jobs > 1:
        with ProcessPoolExecutor(min(jobs, len(taches))) as ex:
            sorties = list(ex.map(analyser_actif, taches))
    else:
        sorties = [analyser_actif(t) for t in taches]
    for asset, t, b in sorties:
        figure_rolling(asset, t, b, args.window, fig / f"alexis_rolling_{asset}.png")
    pd.concat([t for _, t, _ in sorties]).to_csv(
        res / "alexis_rolling.csv", index=False, float_format="%.4f", date_format="%Y-%m-%d")
    bilan = pd.concat([b for _, _, b in sorties])
    bilan.to_csv(res / "alexis_stabilite.csv", index=False, float_format="%.4f")
    colonnes = ["asset", "series", "H", "ci_low", "ci_high", "H_min", "H_max", "part_hors_ic", "H_std",
                "H_std_ref", "p_stabilite", "perm_low", "perm_high", "n_sauts_retires", "H_sauts_gardes", "sigma_jour"]
    print(bilan[bilan["method"] != "cv3"][colonnes].round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--etapes", nargs="+", choices=ETAPES, default=list(ETAPES))
    p.add_argument("--fast", action="store_true", help="50 trajectoires, sorties dans un dossier temporaire")
    p.add_argument("--n-rep", type=int, default=None, help="trajectoires du Monte Carlo (défaut 500, 50 avec --fast)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="nombre de processus")
    p.add_argument("--B", type=int, default=200, help="réplications du bootstrap des IC")
    p.add_argument("--window", type=int, default=500)
    p.add_argument("--step", type=int, default=20)
    p.add_argument("--garder-sauts", action="store_true", help="ne pas retirer les sauts des futures")
    p.add_argument("--donnees", type=Path, default=RACINE / "data" / "raw")
    p.add_argument("--sortie", type=Path, default=None, help="racine des sorties (défaut : le dépôt)")
    p.add_argument("--yahoo", action="store_true", help="télécharge les données gratuites puis s'arrête")
    args = p.parse_args(argv)
    if args.yahoo:
        telecharger_yahoo(args.donnees)
        return 0

    n_rep = args.n_rep or (50 if args.fast else 500)
    base = args.sortie or (Path(tempfile.mkdtemp(prefix="alexis_fast_")) if args.fast else RACINE)
    res, fig = base / "results", base / "reports" / "figures"
    res.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    actifs = charger_tout(args.donnees) if {"mc", "rolling"} & set(args.etapes) else {}
    for etape in args.etapes:
        debut = time.perf_counter()
        print(f"--- {etape}")
        if etape == "mc":
            etape_mc(actifs, res, fig, n_rep, args.B, args.jobs)
        elif etape == "simple_log":
            etape_simple_log(res, fig, min(n_rep, 200), args.jobs)
        else:
            etape_rolling(actifs, res, fig, args, args.jobs)
        print(f"{etape} : {time.perf_counter() - debut:.0f} s")
    print(f"sorties : {base}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
