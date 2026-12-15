"""Estime H par les 6 méthodes sur 3 séries par actif : rendement simple, log-rendement, volatilité.

Responsable : Mathias.

Utilisation (depuis la racine du dépôt) :
    python scripts/run_estimators_multiasset.py --synthetic            # démo sans données
    python scripts/run_estimators_multiasset.py                        # data/raw/<asset_id>.csv
    python scripts/run_estimators_multiasset.py --assets EURUSD BTC --B 200
    python scripts/run_estimators_multiasset.py --synthetic --sensitivity   # + figure de M

Les trois séries (contrat d'équipe) :
    simple : P_t / P_{t-1} - 1           -> estimate_hurst(input="increments")
    log    : ln(P_t / P_{t-1})           -> estimate_hurst(input="increments")
    vol    : log-volatilité (rv, 21 j)   -> estimate_hurst(input="path")
Cas particuliers : UST10_YLD (un taux n'est pas un prix : variation de taux en
points de base, la même pour "simple" et "log") ; VIX (c'est déjà une volatilité :
la série "vol" est son log-niveau).

Les modules de Jennifer (pi2.data.assets) et de Rayan (pi2.data.volatility) sont
utilisés dès qu'ils sont sur main ; sinon on prend un repli minimal défini ici
(chargeur de pi2.data.bloomberg, vol réalisée glissante).

Sorties :
    results/mathias_estimators.csv  (ou *_synthetic.csv avec --synthetic)
    reports/figures/mathias_methods_by_asset.png  (idem *_synthetic)
    reports/figures/mathias_sensitivity_M.png     (avec --sensitivity)
Format « tidy » du contrat : asset, series, method, H, ci_low, ci_high, n, start, end,
plus C, ci_method, status, note et (en synthétique) H_true.
Attention : la vol est une vol réalisée sur fenêtre glissante de 21 jours (fenêtres qui se
chevauchent) : ses incréments sont filtrés (1 - L^21), ce qui fait descendre R/S et GPH
(qui travaillent sur np.diff de la trajectoire) ; H < 0 est un artefact, pas un résultat.
Les données Bloomberg ne sont JAMAIS committées (data/raw est ignoré par git).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from pi2.estimators.api import METHODS, estimate_hurst  # noqa: E402
from pi2.estimators.sensitivity import plot_sensitivity_M, sensitivity_M  # noqa: E402
from pi2.fbm.simulation import simulate_fgn  # noqa: E402

# --- repli : modules de Jennifer et de Rayan s'ils existent -----------------
try:
    from pi2.data.assets import build_return_series, load_asset  # type: ignore
except ImportError:
    load_asset = build_return_series = None
try:
    from pi2.data.volatility import build_vol_series  # type: ignore
except ImportError:
    build_vol_series = None

# identifiant interne -> type ("price" | "yield" | "vol"), d'après le bloc commun
ASSETS = {
    "EURUSD": "price",
    "XAU": "price",
    "GC1": "price",
    "UST10_FUT": "price",
    "UST10_YLD": "yield",
    "BTC": "price",
    "VIX": "vol",
    "CL1": "price",
    "NG1": "price",
    "HG1": "price",
    "C1": "price",
}
SERIES = ("simple", "log", "vol")
FENETRE_VOL = 21

# paramètres de la démo synthétique : (H vrai, volatilité journalière, nb de jours)
SYNTHETIQUE = {
    "EURUSD": (0.50, 0.005, 2600),
    "XAU": (0.52, 0.009, 2600),
    "GC1": (0.52, 0.009, 2600),
    "UST10_FUT": (0.50, 0.004, 2600),
    "UST10_YLD": (0.48, 0.05, 2600),  # écart-type quotidien du taux en % (pas un prix)
    "BTC": (0.55, 0.04, 3650),
    "VIX": (0.20, 0.30, 2600),  # H du log-niveau (trajectoire), 0.30 = échelle de la trajectoire
    "CL1": (0.50, 0.02, 2600),
    "NG1": (0.47, 0.03, 2600),
    "HG1": (0.50, 0.015, 2600),
    "C1": (0.50, 0.015, 2600),
}


# ---------------------------------------------------------------------------
# construction des séries
# ---------------------------------------------------------------------------

def donnees_synthetiques(asset: str, seed: int = 0) -> pd.DataFrame:
    """Prix (ou taux, ou VIX) simulés à partir d'un fGn de H connu, colonne PX_LAST."""
    H, sigma, n = SYNTHETIQUE[asset]
    rng = np.random.default_rng(seed + sorted(SYNTHETIQUE).index(asset))
    g = simulate_fgn(n, H, rng)  # incréments de fBm au pas 1, variance 1
    if ASSETS[asset] == "yield":
        niveau = 3.0 + sigma * np.cumsum(g)
    elif ASSETS[asset] == "vol":
        niveau = np.exp(3.0 + sigma * np.cumsum(g) / n**H * 5)  # log-niveau = fBm de Hurst H
    else:
        niveau = 100.0 * np.exp(sigma * np.cumsum(g))
    idx = (
        pd.date_range(end="2026-12-11", periods=n + 1, freq="D")
        if asset == "BTC"
        else pd.bdate_range(end="2026-12-11", periods=n + 1)
    )
    return pd.DataFrame({"PX_LAST": np.concatenate([[niveau[0]], niveau])}, index=idx)


def charger(asset: str) -> pd.DataFrame:
    """DataFrame avec colonne PX_LAST : module de Jennifer, sinon data/raw/<asset>.csv."""
    if load_asset is not None:
        return load_asset(asset)
    from pi2.data.bloomberg import load_bloomberg_csv

    df = load_bloomberg_csv(RACINE / "data" / "raw" / f"{asset}.csv")
    return df.rename(columns={"px_last": "PX_LAST"})


def serie_rendement(df: pd.DataFrame, asset: str, kind: str) -> pd.Series:
    """Rendement simple/log ; variation de taux en points de base pour un taux."""
    if build_return_series is not None:
        return build_return_series(df, kind)
    prix = df["PX_LAST"]
    if ASSETS[asset] == "yield":
        return (prix.diff() * 100).dropna().rename("r")  # taux en %, donc x100 = bp
    if (prix <= 0).any():
        raise ValueError("prix <= 0 : rendement impossible")
    r = prix.pct_change() if kind == "simple" else np.log(prix).diff()
    return r.dropna().rename("r")


def serie_vol(df: pd.DataFrame, asset: str) -> pd.Series:
    """Log-volatilité (trajectoire) : log-niveau pour le VIX, sinon log de la vol réalisée."""
    if ASSETS[asset] == "vol":
        return np.log(df["PX_LAST"]).rename("log_vix")
    if build_vol_series is not None:
        return build_vol_series(df, method="rv", window=FENETRE_VOL, log=True)
    r = serie_rendement(df, asset, "log")
    rv = (r**2).rolling(FENETRE_VOL, min_periods=FENETRE_VOL).sum()
    vol = np.sqrt(rv).replace(0, np.nan).dropna()
    return np.log(vol).rename("log_vol")


# ---------------------------------------------------------------------------
# estimation
# ---------------------------------------------------------------------------

def estimer_actif(asset: str, df: pd.DataFrame, B: int, ci: bool, H_vrai: float | None) -> list[dict]:
    """Une ligne par (série, méthode)."""
    lignes = []
    series = {
        "simple": (serie_rendement(df, asset, "simple"), "increments"),
        "log": (serie_rendement(df, asset, "log"), "increments"),
        "vol": (serie_vol(df, asset), "path"),
    }
    for nom, (s, mode) in series.items():
        s = s.dropna()
        base = {
            "asset": asset,
            "series": nom,
            "start": s.index[0].date().isoformat() if len(s) else "",
            "end": s.index[-1].date().isoformat() if len(s) else "",
        }
        # vérité connue : rendements des actifs simulés, ou log-niveau du VIX simulé
        connu = H_vrai is not None and (
            (ASSETS[asset] == "vol" and nom == "vol") or (ASSETS[asset] != "vol" and nom in ("simple", "log"))
        )
        for methode in METHODS:
            ligne = dict(base, method=methode, H=np.nan, ci_low=np.nan, ci_high=np.nan, n=len(s),
                         C=np.nan, ci_method="", status="ok",
                         note="C = 1 supposé : valable seulement sur fBm simulé" if methode in ("cv1", "cv2") else "")
            if H_vrai is not None:
                ligne["H_true"] = H_vrai if connu else np.nan
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # cv1/cv2 : avertissement C = 1 déjà connu
                    r = estimate_hurst(s.to_numpy(), methode, input=mode, B=B, ci=ci)
                ligne.update({k: r[k] for k in ("H", "C", "ci_low", "ci_high", "n")})
                if not np.isfinite(r["H"]):
                    ligne["status"] = "pas d'estimation (aucune solution)"
                if ci:
                    ligne["ci_method"] = "asymptotic" if methode in ("cv1", "cv2") else "bootstrap"
            except Exception as e:  # une méthode qui échoue ne doit pas arrêter le pipeline
                ligne["status"] = f"{type(e).__name__}: {e}"[:120]
            lignes.append(ligne)
    return lignes


def figure_methodes(df: pd.DataFrame, chemin: Path, titre: str) -> None:
    """Dispersion des méthodes par actif : un panneau par série, barres = IC à 95 %."""
    styles = {
        "cv1": ("o", "#0072B2"), "cv2": ("s", "#56B4E9"), "cv3": ("^", "#009E73"),
        "cv4": ("v", "#D55E00"), "rs": ("D", "#CC79A7"), "gph": ("P", "#E69F00"),
    }
    actifs = list(dict.fromkeys(df["asset"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, serie in zip(axes, SERIES):
        d = df[df["series"] == serie]
        for j, m in enumerate(METHODS):
            fmt, couleur = styles[m]
            dm = d[d["method"] == m].set_index("asset").reindex(actifs)
            x = np.arange(len(actifs)) + (j - 2.5) * 0.12
            h = dm["H"].to_numpy(float)
            bas, haut = dm["ci_low"].to_numpy(float), dm["ci_high"].to_numpy(float)
            erreur = np.vstack([np.clip(h - bas, 0, None), np.clip(haut - h, 0, None)])
            erreur = np.where(np.isfinite(erreur), erreur, 0)
            # cv1 / cv2 supposent C = 1 : marqueurs creux (hors du cadre sur des données de marché)
            creux = dict(mfc="white") if m in ("cv1", "cv2") else {}
            ax.errorbar(x, h, yerr=erreur, fmt=fmt, color=couleur, ms=4, lw=0.8, capsize=1.5, label=m, **creux)
        if "H_true" in d:
            vrai = d.drop_duplicates("asset").set_index("asset")["H_true"].reindex(actifs)
            ax.plot(np.arange(len(actifs)), vrai, "k_", ms=14, mew=1.5, label="H vrai")
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xticks(np.arange(len(actifs)), actifs, rotation=60, ha="right", fontsize=8)
        ax.set_title({"simple": "Rendement simple", "log": "Log-rendement", "vol": "Log-volatilité"}[serie])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("H estimé")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(titre + "  (marqueurs creux cv1/cv2 : C = 1 supposé, non valable sur données de marché)", fontsize=10)
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_sensibilite_M(chemin: Path, df_reel: dict[str, pd.Series]) -> None:
    """Figure de sensibilité à M : fBm exacts, volatilité simulée, et séries réelles si dispo."""
    rng = np.random.default_rng(7)
    N = 2500
    res, vrai = {}, {}
    for H in (0.3, 0.7):
        g = simulate_fgn(N, H, rng) / N**H
        res[f"fBm exact, H = {H}"] = sensitivity_M(g)
        vrai[f"fBm exact, H = {H}"] = H
    # volatilité stochastique simulée : r = exp(v) * eps, v = fGn de H = 0.8 (vol persistante)
    v = 0.4 * simulate_fgn(N, 0.8, rng)
    r = np.exp(v - v.mean()) * rng.standard_normal(N)
    res["|r| simulé (vol à mémoire longue)"] = sensitivity_M(np.abs(r))
    for nom, s in df_reel.items():
        res[nom] = sensitivity_M(s.to_numpy(), input="path" if "vol" in nom else "increments")
    plot_sensitivity_M(res, chemin, vrai)


# ---------------------------------------------------------------------------
# programme principal
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets", nargs="+", default=list(ASSETS), help="identifiants internes (défaut : tous)")
    p.add_argument("--synthetic", action="store_true", help="fBm simulé au lieu de data/raw/")
    p.add_argument("--B", type=int, default=500, help="réplications du bootstrap (défaut 500)")
    p.add_argument("--no-ci", action="store_true", help="pas d'intervalles de confiance (rapide)")
    p.add_argument("--sensitivity", action="store_true", help="trace aussi la sensibilité à M")
    p.add_argument("--out", type=Path, default=None, help="CSV de sortie")
    args = p.parse_args(argv)

    inconnus = [a for a in args.assets if a not in ASSETS]
    if inconnus:
        p.error(f"actifs inconnus : {inconnus} (attendu : {list(ASSETS)})")

    suffixe = "_synthetic" if args.synthetic else ""
    sortie = args.out or RACINE / "results" / f"mathias_estimators{suffixe}.csv"
    lignes, reel = [], {}
    for asset in args.assets:
        try:
            if args.synthetic:
                df, H_vrai = donnees_synthetiques(asset), SYNTHETIQUE[asset][0]
            else:
                df, H_vrai = charger(asset), None
        except FileNotFoundError:
            print(f"[{asset}] pas de fichier data/raw/{asset}.csv : actif ignoré")
            continue
        except Exception as e:
            print(f"[{asset}] chargement impossible ({type(e).__name__}: {e}) : actif ignoré")
            continue
        print(f"[{asset}] {len(df)} observations, {df.index[0].date()} -> {df.index[-1].date()}")
        lignes += estimer_actif(asset, df, args.B, not args.no_ci, H_vrai)
        if not args.synthetic and asset in ("EURUSD", "BTC", "VIX"):
            reel[f"{asset} (rendement log)"] = serie_rendement(df, asset, "log")
            reel[f"{asset} (log-vol)"] = serie_vol(df, asset)

    if not lignes:
        print("Aucun actif traité : mettre les CSV dans data/raw/ ou utiliser --synthetic.")
        return 1

    res = pd.DataFrame(lignes)
    colonnes = ["asset", "series", "method", "H", "ci_low", "ci_high", "n", "start", "end", "C", "ci_method", "status", "note"]
    if "H_true" in res:
        colonnes.insert(9, "H_true")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    res[colonnes].to_csv(sortie, index=False, float_format="%.5f")
    print(f"résultats : {sortie}")

    titre = "H par actif et par méthode" + (" : DONNÉES SIMULÉES (démo)" if args.synthetic else " : Bloomberg")
    figure_methodes(res, RACINE / "reports" / "figures" / f"mathias_methods_by_asset{suffixe}.png", titre)
    if args.sensitivity:
        figure_sensibilite_M(RACINE / "reports" / "figures" / f"mathias_sensitivity_M{suffixe}.png", reel)
    echecs = res[res["status"] != "ok"]
    if len(echecs):
        print(f"{len(echecs)} estimations ont échoué, voir la colonne status")
    return 0


if __name__ == "__main__":
    sys.exit(main())
