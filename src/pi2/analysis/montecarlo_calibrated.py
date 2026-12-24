"""Monte Carlo calibré sur la taille réelle des séries, et effet rendement simple / log.

Responsable : Alexis.

1. ``monte_carlo_calibre`` : pour chaque (H, N), simule n_rep fBm (Wood-Chan) et applique
   ``estimate_hurst`` (six méthodes). Donne biais, écart-type, RMSE et taux de couverture
   des intervalles de confiance de Mathias.
2. ``simple_vs_log`` : prix simulés P = P0 exp(sigma B_H) ; compare H estimé sur les
   rendements simples et sur les log-rendements.
3. Accès aux actifs (``charger_actif``, ``series_actif``) : utilise ``load_asset`` de
   Jennifer s'il existe, sinon data/raw/<actif>.csv, sinon data/raw/<actif>_yahoo.csv.

Conventions
-----------
- N est le nombre de RENDEMENTS. On simule N + 1 points B(i/(N+1)) et on passe les N
  incréments à ``estimate_hurst(input="increments")``, comme pour un actif réel.
- Avec cette normalisation C = 1 : cv1 et cv2 sont donc valides ici, mais seulement ici.
- Graines : dérivées de (seed, H, N) comme dans ``montecarlo.simulate_estimates``. Le
  résultat ne dépend ni de l'ordre des listes ni du nombre de processus.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from pi2.analysis.montecarlo import summarize
from pi2.data.bloomberg import compute_returns, load_bloomberg_csv
from pi2.data.volatility import build_vol_series, sauts_suspects
from pi2.estimators.api import METHODS, estimate_hurst
from pi2.fbm.simulation import simulate_fbm, simulate_fgn

try:  # module de Jennifer : pas encore sur main
    from pi2.data.assets import load_asset
except ImportError:
    load_asset = None

# identifiant interne -> nature de la série
ACTIFS = {
    "EURUSD": "prix", "XAU": "prix", "GC1": "future", "UST10_FUT": "future",
    "UST10_YLD": "taux", "BTC": "prix", "VIX": "vol", "CL1": "future",
    "NG1": "future", "HG1": "future", "C1": "future",
}
H_DEFAUT = (0.1, 0.3, 0.5, 0.7)
N_REPLI = (1000, 2500, 3650, 5000)
SEUIL_SAUT = 10.0  # écarts-types robustes, même règle que Rayan
FENETRE_VOL = 21

# critères de fiabilité, appliqués au pire des H testés
BIAIS_MAX, RMSE_MAX, COUVERTURE_MIN = 0.02, 0.05, 0.85


# ---------------------------------------------------------------------------
# accès aux actifs
# ---------------------------------------------------------------------------

def charger_actif(asset: str, dossier: Path) -> tuple[pd.DataFrame, str]:
    """(DataFrame avec PX_LAST, source). FileNotFoundError si aucune donnée."""
    if load_asset is not None:
        try:
            return load_asset(asset), "load_asset"
        except FileNotFoundError:
            pass
    for nom, source in ((f"{asset}.csv", "Bloomberg"), (f"{asset}_yahoo.csv", "Yahoo")):
        chemin = Path(dossier) / nom
        if chemin.exists():
            return load_bloomberg_csv(chemin).rename(columns={"px_last": "PX_LAST"}), source
    raise FileNotFoundError(f"pas de données pour {asset} dans {dossier}")


def rendements(prix: pd.Series, asset: str, kind: str, retirer_sauts: bool = True) -> pd.Series:
    """Rendements "simple" ou "log" d'un actif, avec les cas particuliers de l'équipe.

    - taux : variation de niveau en points de base (la même pour "simple" et "log") ;
    - prix <= 0 (CL1 le 20/04/2020) : jour retiré, avec un warning ;
    - futures : rendements au-delà de SEUIL_SAUT écarts-types robustes retirés (sauts de
      roll possibles). Le masque est calculé sur les log-rendements, pour que les séries
      simple et log gardent exactement les mêmes jours.
    """
    prix = prix.dropna().astype(float)
    nature = ACTIFS[asset]
    if nature == "taux":
        return (prix.diff().iloc[1:] * 100).rename("r")
    if (prix <= 0).any():
        warnings.warn(f"{asset} : {int((prix <= 0).sum())} prix <= 0 retiré(s)", RuntimeWarning, stacklevel=2)
        prix = prix[prix > 0]
    r = compute_returns(prix, kind)
    if nature == "future" and retirer_sauts:
        r = r[~sauts_suspects(compute_returns(prix, "log"), SEUIL_SAUT)]
    return r


def series_actif(df: pd.DataFrame, asset: str, retirer_sauts: bool = True) -> dict[str, tuple[pd.Series, str]]:
    """Séries à analyser : nom -> (série, input pour estimate_hurst).

    simple, log : rendements. vol : série du contrat, log de la vol réalisée 21 jours
    (log-niveau pour le VIX). abs_r : |rendement|, traité comme des incréments ; ajouté
    parce que la vol glissante 21 jours ne permet pas de lire H (voir rolling_hurst).
    """
    prix = df["PX_LAST"].dropna()
    r = {k: rendements(prix, asset, k, retirer_sauts) for k in ("simple", "log")}
    if ACTIFS[asset] == "vol":
        vol = np.log(prix)
    else:
        vol = vol_depuis_rendements(r["log"])
    return {
        "simple": (r["simple"], "increments"),
        "log": (r["log"], "increments"),
        "vol": (vol, "path"),
        "abs_r": (r["log"].abs(), "increments"),
    }


def vol_depuis_rendements(r: pd.Series) -> pd.Series:
    """log rv 21 jours de Rayan (build_vol_series), à partir de rendements déjà nettoyés.

    On lui passe la somme cumulée des rendements avec returns_kind="diff" : il retrouve
    exactement r, donc la même vol, y compris pour un taux ou après retrait des sauts.
    """
    r = pd.Series(r, dtype=float)
    niveau = pd.Series(np.concatenate([[0.0], np.cumsum(r.to_numpy())]))
    vol = build_vol_series(niveau, "rv", window=FENETRE_VOL, log=True, returns_kind="diff")
    vol.index = r.index[vol.index.to_numpy() - 1]
    return vol


# ---------------------------------------------------------------------------
# Monte Carlo calibré
# ---------------------------------------------------------------------------

def _graines(seed: int, H: float, N: int, n_rep: int) -> np.ndarray:
    return np.random.SeedSequence([seed, int(round(H * 1e6)), int(N)]).generate_state(n_rep)


def _bloc_mc(tache: tuple) -> list[tuple]:
    """Un paquet de trajectoires (exécuté dans un processus) : (H, N, méthode, k, h, bas, haut)."""
    H, N, methodes, numeros, graines, n_ic, B = tache
    lignes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avertissements attendus : C = 1 pour cv1/cv2, domaine de a1
        for k, g in zip(numeros, graines):
            x = np.diff(simulate_fbm(N + 1, H, 1.0, int(g)))
            for m in methodes:
                try:
                    e = estimate_hurst(x, m, ci=k < n_ic, B=B, seed=int(g))
                    lignes.append((H, N, m, k, e["H"], e["ci_low"], e["ci_high"]))
                except (ValueError, ArithmeticError):
                    lignes.append((H, N, m, k, np.nan, np.nan, np.nan))
    return lignes


def monte_carlo_calibre(
    N_list: Sequence[int],
    H_list: Sequence[float] = H_DEFAUT,
    methodes: Sequence[str] = METHODS,
    n_rep: int = 500,
    n_ic: int | None = None,
    B: int = 200,
    seed: int = 0,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Une ligne par (méthode, N, H) : biais, écart-type, RMSE, couverture de l'IC à 95 %.

    n_ic : nombre de trajectoires sur lesquelles l'IC est calculé (défaut : toutes).
    B : réplications du bootstrap. n_jobs : nombre de processus (sans effet sur le résultat).
    """
    if n_rep < 1:
        raise ValueError("n_rep doit être >= 1")
    n_ic = n_rep if n_ic is None else min(n_ic, n_rep)
    taches = []
    # N décroissant : les paquets les plus longs d'abord, pour bien remplir les processus
    for N in sorted({int(n) for n in N_list}, reverse=True):
        for H in H_list:
            g = _graines(seed, float(H), N, n_rep)
            for k in range(0, n_rep, 25):
                numeros = range(k, min(k + 25, n_rep))
                taches.append((float(H), N, tuple(methodes), numeros, g[k : k + 25], n_ic, B))
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            blocs = list(ex.map(_bloc_mc, taches))
    else:
        blocs = [_bloc_mc(t) for t in taches]
    brut = pd.DataFrame(
        [ligne for b in blocs for ligne in b],
        columns=["H_true", "N", "method", "k", "H", "ci_low", "ci_high"],
    )
    sorties = []
    for (m, N, H), d in brut.groupby(["method", "N", "H_true"], sort=True):
        res = summarize({(H, N): d["H"].to_numpy()}).iloc[0]
        ic = d[np.isfinite(d["ci_low"]) & np.isfinite(d["ci_high"])]
        sorties.append({
            "method": m, "N": int(N), "H_true": H,
            **{c: res[c] for c in ("mean", "bias", "std", "rmse")},
            "coverage": ((ic["ci_low"] <= H) & (H <= ic["ci_high"])).mean() if len(ic) else np.nan,
            "ci_width": (ic["ci_high"] - ic["ci_low"]).mean() if len(ic) else np.nan,
            "n_ok": int(res["n_ok"]), "n_ci": len(ic), "n_rep": n_rep,
        })
    return pd.DataFrame(sorties)


def fiabilite(mc: pd.DataFrame) -> pd.DataFrame:
    """Verdict par (méthode, N), sur le PIRE des H testés (H est inconnu en pratique).

    "fiable"        : |biais| <= 0,02, RMSE <= 0,05 et couverture >= 85 % ;
    "H oui, IC non" : la valeur ponctuelle est bonne mais l'IC couvre mal ;
    "non fiable"    : le reste ;
    "fBm seulement" : cv1 et cv2, qui supposent C = 1 (faux sur un actif réel).
    """
    lignes = []
    for (m, N), d in mc.groupby(["method", "N"]):
        biais, rmse, couv = d["bias"].abs().max(), d["rmse"].max(), d["coverage"].min()
        if m in ("cv1", "cv2"):
            verdict = "fBm seulement"
        elif biais <= BIAIS_MAX and rmse <= RMSE_MAX:
            verdict = "fiable" if couv >= COUVERTURE_MIN else "H oui, IC non"
        else:
            verdict = "non fiable"
        lignes.append({"method": m, "N": int(N), "biais_max": biais, "rmse_max": rmse,
                       "couverture_min": couv, "verdict": verdict})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# rendement simple ou log
# ---------------------------------------------------------------------------

def prix_simules(n: int, H: float, sigma: float, rng: np.random.Generator, P0: float = 100.0) -> np.ndarray:
    """n + 1 prix P = P0 exp(sigma B_H), B_H au pas d'un jour : sigma est la vol journalière."""
    return P0 * np.exp(sigma * np.concatenate([[0.0], np.cumsum(simulate_fgn(n, H, rng))]))


def _bloc_simple_log(tache: tuple) -> list[dict]:
    H, n, sigmas, methodes, graines = tache
    lignes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, g in enumerate(graines):
            for s in sigmas:
                # même graine pour tous les sigma : seule la volatilité change
                p = pd.Series(prix_simules(n, H, s, np.random.default_rng(int(g))))
                r_log, r_simple = (compute_returns(p, c).to_numpy() for c in ("log", "simple"))
                for m in methodes:
                    h_log = estimate_hurst(r_log, m, ci=False)["H"]
                    h_simple = estimate_hurst(r_simple, m, ci=False)["H"]
                    lignes.append({"H_true": H, "sigma": s, "method": m, "k": k,
                                   "H_log": h_log, "H_simple": h_simple})
    return lignes


def simple_vs_log(
    sigmas: Sequence[float] = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
    H_list: Sequence[float] = (0.3, 0.5, 0.7),
    n: int = 2500,
    methodes: Sequence[str] = ("cv3", "cv4", "rs", "gph"),
    n_rep: int = 200,
    seed: int = 0,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Écart H_simple - H_log par (H, sigma, méthode).

    cv1 et cv2 sont exclus : ils supposent C = 1, ce qui est faux dès que sigma varie.
    ``ecart_abs`` est l'écart absolu moyen, ``ecart_moyen`` l'écart signé (biais) et
    ``ratio_bruit`` l'écart absolu moyen divisé par l'écart-type de H_log entre trajectoires.
    """
    taches = [(float(H), int(n), tuple(sigmas), tuple(methodes), _graines(seed, float(H), n, n_rep))
              for H in H_list]
    if n_jobs > 1:
        with ProcessPoolExecutor(min(n_jobs, len(taches))) as ex:
            blocs = list(ex.map(_bloc_simple_log, taches))
    else:
        blocs = [_bloc_simple_log(t) for t in taches]
    brut = pd.DataFrame([ligne for b in blocs for ligne in b])
    brut["d"] = brut["H_simple"] - brut["H_log"]
    lignes = []
    for (H, s, m), d in brut.groupby(["H_true", "sigma", "method"]):
        bruit = d["H_log"].std(ddof=1)
        lignes.append({
            "method": m, "H_true": H, "sigma": s, "n": n, "n_rep": n_rep,
            "H_log": d["H_log"].mean(), "H_simple": d["H_simple"].mean(),
            "ecart_moyen": d["d"].mean(), "ecart_abs": d["d"].abs().mean(),
            "ecart_abs_q95": d["d"].abs().quantile(0.95), "ratio_bruit": d["d"].abs().mean() / bruit,
        })
    return pd.DataFrame(lignes)
