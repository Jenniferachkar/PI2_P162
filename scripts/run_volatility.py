"""Volatilité multi-actifs : proxys de vol, puis H de la log-vol (moments, R/S, GPH).

Responsable : Rayan.

Utilisation (depuis la racine du dépôt) :
    python scripts/run_volatility.py                      # tous les actifs trouvés dans data/raw/
    python scripts/run_volatility.py --assets EURUSD BTC VIX
    python scripts/run_volatility.py --demo               # données synthétiques, sans Bloomberg

Pour chaque actif :
    1. chargement (load_asset de Jennifer si elle est sur main, sinon chargeur local
       qui lit data/raw/<ID>.csv|xlsx ou data/raw/<ticker>.csv avec Date, PX_LAST,
       et PX_OPEN/PX_HIGH/PX_LOW si exportés) ;
    2. log-vol par 4 méthodes (rv, abs, parkinson, gk) et 4 fenêtres (1, 5, 21, 63 jours) ;
    3. H de chaque log-vol par la méthode des moments, R/S et GPH.
Cas particuliers : UST10_YLD en variations de taux ; VIX traité à part (son log-niveau
EST une série de vol) et comparé à la vol réalisée du S&P si un fichier SPX est dans
data/raw ; BTC annualisé sur 365 jours ; futures : sauts de roll signalés et retirés
(rv, abs) au-delà de 10 écarts-types robustes.

Sorties :
    results/rayan_volatility.csv           (tidy : asset, series, method, H, ci_low, ci_high, n, start, end, ...)
    reports/figures/rayan_logvol_<ID>.png  log-vol par méthode (fenêtre 21 j)
    reports/figures/rayan_moments_<ID>.png droites des moments + linéarité en q
    reports/figures/rayan_h_par_methode.png H (moments) par actif et par proxy de vol
    reports/figures/rayan_vix_vs_spx.png   si un fichier SPX est disponible
En mode --demo, tout part dans un dossier temporaire (rien à committer).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from pi2.analysis.rough_vol import (  # noqa: E402
    estimate_h_moments,
    hurst_log_vol,
    lags_pour_fenetre,
    plot_moments,
)
from pi2.data import bloomberg  # noqa: E402
from pi2.data.volatility import METHODES, build_vol_series, sauts_suspects  # noqa: E402
from pi2.fbm.simulation import simulate_fbm  # noqa: E402

try:  # chargeur commun de Jennifer, s'il est déjà sur main
    from pi2.data.assets import load_asset as _load_asset_commun
except ImportError:
    _load_asset_commun = None

EXTENSIONS = {".csv", ".txt", ".xlsx"}
FENETRES = (1, 5, 21, 63)
SEUIL_SAUT = 10.0
GRAINE = 2027

# identifiant interne -> ticker Bloomberg (à vérifier avec DES) et type d'actif
ACTIFS: dict[str, dict] = {
    "EURUSD": {"ticker": "EURUSD Curncy", "type": "fx"},
    "XAU": {"ticker": "XAU Curncy", "type": "spot"},
    "GC1": {"ticker": "GC1 Comdty", "type": "future"},
    "UST10_FUT": {"ticker": "TY1 Comdty", "type": "future"},
    "UST10_YLD": {"ticker": "USGG10YR Index", "type": "taux"},
    "BTC": {"ticker": "XBTUSD Curncy", "type": "crypto"},
    "VIX": {"ticker": "VIX Index", "type": "vol"},
    "CL1": {"ticker": "CL1 Comdty", "type": "future"},
    "NG1": {"ticker": "NG1 Comdty", "type": "future"},
    "HG1": {"ticker": "HG1 Comdty", "type": "future"},
    "C1": {"ticker": "C 1 Comdty", "type": "future"},
}
NOMS_SPX = ("SPX", "SPXINDEX", "GSPC", "SP500")
ALIAS_CHAMPS = {"PX_LAST": ("PX_LAST", "LAST_PRICE", "CLOSE"), "PX_OPEN": ("PX_OPEN", "OPEN"),
                "PX_HIGH": ("PX_HIGH", "HIGH"), "PX_LOW": ("PX_LOW", "LOW")}


# ---------------------------------------------------------------------------
# chargement (repli local tant que load_asset n'est pas sur main)
# ---------------------------------------------------------------------------

def _norm(texte: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", texte.upper())


def trouver_fichier(asset_id: str, raw: Path, ticker: str | None = None) -> Path | None:
    """Fichier de data/raw pour un actif : <ID>.csv, <ID>_xxx.csv ou <ticker>.csv (casse et espaces ignorés)."""
    if not raw.is_dir():
        return None
    candidats = sorted(p for p in raw.iterdir() if p.suffix.lower() in EXTENSIONS)
    cles = {_norm(asset_id)} | ({_norm(ticker)} if ticker else set())
    for p in candidats:
        if _norm(p.stem) in cles:
            return p
    for p in candidats:
        if p.stem.upper().startswith(asset_id.upper() + "_") or (
            ticker and _norm(p.stem).startswith(_norm(ticker))
        ):
            return p
    return None


def lire_ohlc(path: Path) -> pd.DataFrame:
    """Lit un export Bloomberg avec PX_LAST (+ PX_OPEN, PX_HIGH, PX_LOW si présents).

    Réutilise les fonctions de lecture de Jennifer (séparateur, dates, virgule
    décimale, #N/A...). Si aucune colonne n'est reconnue, on retombe sur
    load_bloomberg_csv (PX_LAST seul).
    """
    brut = bloomberg._lire_brut(path)
    i_entete = bloomberg._trouver_ligne_entete(brut)
    noms = [_norm(str(c)) for c in brut.iloc[i_entete].tolist()]
    corps = brut.iloc[i_entete + 1:]
    i_date = next(i for i, n in enumerate(noms) if n in ("DATE", "DATES"))
    colonnes = {}
    for champ, alias in ALIAS_CHAMPS.items():
        for i, n in enumerate(noms):
            if i > i_date and n in {_norm(a) for a in alias}:
                colonnes[champ] = corps.iloc[:, i].map(bloomberg._vers_float).astype(float).to_numpy()
                break
    if "PX_LAST" not in colonnes:
        prix = bloomberg.load_bloomberg_csv(path)
        return prix.rename(columns={"px_last": "PX_LAST"})
    dates = bloomberg._vers_dates(corps.iloc[:, i_date])
    df = pd.DataFrame(colonnes, index=pd.DatetimeIndex(dates.to_numpy(), name="date"))
    df = df[df.index.notna()].dropna(subset=["PX_LAST"])
    df = df[~df.index.duplicated(keep="last")].sort_index(kind="stable")
    if df.empty:
        raise ValueError(f"aucune donnée exploitable dans {path.name}")
    return df


def charger_actif(asset_id: str, raw: Path, utiliser_commun: bool = True) -> pd.DataFrame:
    """load_asset de Jennifer si disponible, sinon lecture locale de data/raw."""
    if utiliser_commun and _load_asset_commun is not None:
        return _load_asset_commun(asset_id)
    ticker = ACTIFS.get(asset_id, {}).get("ticker")
    chemin = trouver_fichier(asset_id, raw, ticker)
    if chemin is None:
        raise FileNotFoundError(f"aucun fichier pour {asset_id} ({ticker}) dans {raw}")
    return lire_ohlc(chemin)


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------

def _periode(serie: pd.Series) -> dict:
    return {"start": serie.index.min().date().isoformat(), "end": serie.index.max().date().isoformat()}


def analyser_log_vol(log_vol: pd.Series, asset: str, vol_method: str, window: int,
                     extra: dict | None = None) -> tuple[list[dict], dict | None]:
    """H d'une log-vol par moments, R/S et GPH. Renvoie (lignes du CSV, résultat moments)."""
    lags = lags_pour_fenetre(max(1, window), len(log_vol))
    table = hurst_log_vol(log_vol.to_numpy(), lags=lags)
    commun = {"asset": asset, "series": "vol", "vol_method": vol_method, "window": window,
              **_periode(log_vol), **(extra or {})}
    lignes = [{**commun, **ligne} for ligne in table.to_dict("records")]
    try:
        moments = estimate_h_moments(log_vol.to_numpy(), lags=lags)
    except ValueError:
        moments = None
    return lignes, moments


def analyser_actif(asset_id: str, df: pd.DataFrame, fig_dir: Path, prefixe: str = "rayan") -> list[dict]:
    """Toutes les combinaisons méthode x fenêtre pour un actif (hors VIX)."""
    info = ACTIFS.get(asset_id, {"type": "spot"})
    kind = "diff" if info["type"] == "taux" else "log"
    periodes = 365 if info["type"] == "crypto" else 252
    seuil = SEUIL_SAUT if info["type"] == "future" else None

    # sauts de roll : on les signale (dates à vérifier à la main)
    n_sauts = 0
    if seuil is not None:
        prix = df[[c for c in df.columns if str(c).upper() == "PX_LAST"][0]]
        prix = prix[prix > 0]
        r = np.log(prix).diff().dropna()
        sauts = sauts_suspects(r, seuil)
        n_sauts = int(sauts.sum())
        if n_sauts:
            dates = ", ".join(d.date().isoformat() for d in r.index[sauts][:5])
            print(f"  {asset_id} : {n_sauts} saut(s) > {seuil:g} écarts-types robustes retirés de rv/abs ({dates}...)")

    lignes, series_21, moments_par_proxy = [], {}, {}
    for methode in METHODES:
        for w in FENETRES:
            if methode == "rv" and w == 1:
                continue  # identique à abs avec w = 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    lv = build_vol_series(df, methode, w, log=True, returns_kind=kind,
                                          periods_per_year=periodes, jump_threshold=seuil)
            except ValueError as erreur:
                if w == FENETRES[0] or methode == "rv":
                    print(f"  {asset_id} / {methode} : ignoré ({erreur})")
                continue
            nouvelles, moments = analyser_log_vol(lv, asset_id, methode, w, {"n_sauts": n_sauts})
            lignes += nouvelles
            if w == 21:
                series_21[methode] = lv
            if moments is not None:
                moments_par_proxy[(methode, w)] = moments

    # figure des moments : proxy journalier non lissé si OHLC, sinon rv 21 jours
    references = [("gk", 1), ("parkinson", 1), ("rv", 21)]
    moments_ref = next(((r, moments_par_proxy[r]) for r in references if r in moments_par_proxy), None)

    if series_21:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        for methode, lv in series_21.items():
            ax.plot(lv.index, lv.values, lw=0.8, label=methode)
        ax.set_title(f"{asset_id} : log-volatilité journalière, fenêtre 21 jours")
        ax.set_ylabel("log sigma (échelle 1 jour)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefixe}_logvol_{asset_id}.png", dpi=130)
        plt.close(fig)
    if moments_ref is not None:
        (m, w), res = moments_ref
        plot_moments(res, f"{asset_id} : log-vol {m} (fenêtre {w} j), Δ = {res['lag_min']} à {res['lag_max']} j",
                     fig_dir / f"{prefixe}_moments_{asset_id}.png")
    return lignes


def analyser_vix(df: pd.DataFrame, raw: Path, fig_dir: Path, prefixe: str = "rayan") -> list[dict]:
    """Le log-niveau du VIX est déjà une log-vol : H direct, puis comparaison au S&P."""
    col = [c for c in df.columns if str(c).upper() == "PX_LAST"][0]
    niveau = df[col].dropna()
    log_vix = np.log(niveau[niveau > 0] / 100.0).rename("log_vix")
    lignes, moments = analyser_log_vol(log_vix, "VIX", "niveau", 1)
    if moments is not None:
        plot_moments(moments, "VIX : log du niveau (vol implicite 30 j)", fig_dir / f"{prefixe}_moments_VIX.png")

    chemin_spx = next((p for p in sorted(raw.iterdir()) if p.suffix.lower() in EXTENSIONS
                       and any(_norm(p.stem).startswith(n) for n in NOMS_SPX)), None) if raw.is_dir() else None
    if chemin_spx is None:
        print("  VIX : pas de fichier SPX dans data/raw, comparaison avec la vol réalisée du S&P sautée")
        return lignes
    spx = lire_ohlc(chemin_spx)
    rv_spx = build_vol_series(spx, "rv", 21, log=True, annualize=True)
    commun = log_vix.to_frame().join(rv_spx, how="inner").dropna()
    correlation = float(commun.corr().iloc[0, 1])
    nouvelles, _ = analyser_log_vol(rv_spx, "SPX", "rv", 21,
                                    {"note": f"comparaison VIX ({chemin_spx.name}), corr. log-niveaux {correlation:.2f}"})
    lignes += nouvelles

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(commun.index, commun.iloc[:, 0], lw=0.8, label="log(VIX / 100)")
    ax.plot(commun.index, commun.iloc[:, 1], lw=0.8, label="log vol réalisée S&P 21 j (annualisée)")
    ax.set_title(f"VIX et vol réalisée du S&P (corrélation des log-niveaux : {correlation:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{prefixe}_vix_vs_spx.png", dpi=130)
    plt.close(fig)
    return lignes


def figure_h_par_methode(table: pd.DataFrame, chemin: Path) -> None:
    """Carte de chaleur : H (moments) par actif (lignes) et par proxy de vol x fenêtre (colonnes)."""
    t = table[(table["method"] == "moments") & table["H"].notna()].copy()
    if t.empty:
        return
    t["proxy"] = t["vol_method"] + " " + t["window"].astype(int).astype(str) + "j"
    grille = t.pivot_table(index="asset", columns="proxy", values="H", aggfunc="first")
    ordre = (["niveau"] + list(METHODES)).index
    grille = grille[sorted(grille.columns, key=lambda c: (ordre(c.split()[0]), int(c.split()[1][:-1])))]
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * grille.shape[1], 1.2 + 0.45 * grille.shape[0]))
    image = ax.imshow(grille.to_numpy(dtype=float), cmap="RdBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(grille.shape[1]), grille.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(grille.shape[0]), grille.index, fontsize=8)
    for i in range(grille.shape[0]):
        for j in range(grille.shape[1]):
            v = grille.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v - 0.5) > 0.3 else "black")
    fig.colorbar(image, ax=ax, label="H (moments) ; 0,5 = brownien")
    ax.set_title("H de la log-volatilité par actif et par proxy")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def resume_markdown(table: pd.DataFrame) -> str:
    """Petit tableau à copier dans le compte rendu : H (moments) des proxys principaux + R/S et GPH."""
    t = table[table["H"].notna()].copy()
    if t.empty:
        return "(aucun résultat)"
    t["col"] = t["method"] + " " + t["vol_method"] + " " + t["window"].astype(int).astype(str) + "j"
    gardees = [c for c in ("moments gk 1j", "moments parkinson 1j", "moments rv 21j", "moments niveau 1j",
                           "rs rv 21j", "gph rv 21j", "rs niveau 1j", "gph niveau 1j") if c in set(t["col"])]
    grille = t[t["col"].isin(gardees)].pivot_table(index="asset", columns="col", values="H", aggfunc="first")
    grille = grille[[c for c in gardees if c in grille.columns]]
    entete = "| actif | " + " | ".join(grille.columns) + " |"
    sep = "|---|" + "---|" * grille.shape[1]
    lignes = [f"| {a} | " + " | ".join("" if pd.isna(v) else f"{v:.2f}" for v in row) + " |"
              for a, row in grille.iterrows()]
    return "\n".join([entete, sep, *lignes])


# ---------------------------------------------------------------------------
# données synthétiques (--demo et tests)
# ---------------------------------------------------------------------------

def simuler_ohlc(n_jours: int, H: float, nu: float = 0.3, sigma: float = 0.01, pas: int = 50,
                 graine: int = 0, depart: float = 100.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Modèle à vol rugueuse : log sigma_t = log sigma + nu * B_H(t) (t en jours), prix brownien
    intrajournalier de vol sigma_t, échantillonné `pas` fois par jour. Renvoie (OHLC, log sigma)."""
    rng = np.random.default_rng(graine)
    b = simulate_fbm(n_jours, H, seed=graine) * n_jours**H   # incréments d'écart-type 1 sur 1 jour
    log_sigma = np.log(sigma) + nu * b
    chocs = rng.standard_normal((n_jours, pas)) * (np.exp(log_sigma)[:, None] / np.sqrt(pas))
    chemins = np.log(depart) + np.concatenate([[0.0], np.cumsum(chocs.ravel())])
    ouverture = chemins[:-1:pas]
    blocs = np.lib.stride_tricks.sliding_window_view(chemins, pas + 1)[::pas]
    dates = pd.bdate_range("2015-01-02", periods=n_jours, name="date")
    df = pd.DataFrame({"PX_OPEN": np.exp(ouverture), "PX_HIGH": np.exp(blocs.max(axis=1)),
                       "PX_LOW": np.exp(blocs.min(axis=1)), "PX_LAST": np.exp(blocs[:, -1])}, index=dates)
    return df, log_sigma


def ecrire_demo(dossier: Path, n_jours: int = 1500) -> list[str]:
    """Écrit des fichiers factices au format Bloomberg dans `dossier` et renvoie les actifs créés."""
    dossier.mkdir(parents=True, exist_ok=True)

    def ecrire(nom: str, df: pd.DataFrame) -> None:
        sortie = df.copy()
        sortie.index = sortie.index.strftime("%Y-%m-%d")
        sortie.index.name = "Date"
        (dossier / f"{nom}.csv").write_text("Source,DEMO synthétique (pas Bloomberg)\n" + sortie.to_csv())

    rugueux, log_sigma = simuler_ohlc(n_jours, 0.1, graine=GRAINE)
    ecrire("EURUSD", rugueux)
    future, _ = simuler_ohlc(n_jours, 0.5, nu=0.02, graine=GRAINE + 1)
    future.iloc[n_jours // 2:] *= 1.15            # saut de roll artificiel de +15 %
    ecrire("CL1", future)
    taux, _ = simuler_ohlc(n_jours, 0.3, nu=0.08, sigma=0.02, graine=GRAINE + 2, depart=3.0)
    ecrire("UST10_YLD", taux[["PX_LAST"]])   # PX_LAST seul : pas de Parkinson/GK
    vix = pd.DataFrame({"PX_LAST": 100 * np.sqrt(252) * np.exp(log_sigma)}, index=rugueux.index)
    ecrire("VIX", vix)
    ecrire("SPX", rugueux)
    return ["EURUSD", "CL1", "UST10_YLD", "VIX"]


# ---------------------------------------------------------------------------
# programme principal
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="H de la log-volatilité, multi-actifs")
    parser.add_argument("--raw", type=Path, default=RACINE / "data" / "raw")
    parser.add_argument("--assets", nargs="*", default=list(ACTIFS), help="identifiants internes")
    parser.add_argument("--out", type=Path, default=None, help="CSV de sortie")
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="données synthétiques dans un dossier temporaire")
    parser.add_argument("--demo-jours", type=int, default=1500)
    args = parser.parse_args(argv)

    if args.demo:
        base = Path(tempfile.mkdtemp(prefix="pi2_rayan_demo_"))
        args.raw = base / "raw"
        args.assets = ecrire_demo(args.raw, args.demo_jours)
        args.out = args.out or base / "rayan_volatility_demo.csv"
        args.fig_dir = args.fig_dir or base / "figures"
        prefixe, utiliser_commun = "rayan_demo", False
        print(f"MODE DEMO (données synthétiques) -> {base}")
    else:
        args.out = args.out or RACINE / "results" / "rayan_volatility.csv"
        args.fig_dir = args.fig_dir or RACINE / "reports" / "figures"
        prefixe, utiliser_commun = "rayan", True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    lignes = []
    for asset_id in args.assets:
        try:
            df = charger_actif(asset_id, args.raw, utiliser_commun)
        except (FileNotFoundError, ValueError) as erreur:
            print(f"- {asset_id} : sauté ({erreur})")
            continue
        print(f"- {asset_id} : {len(df)} jours, colonnes {list(df.columns)}")
        if asset_id == "VIX":
            lignes += analyser_vix(df, args.raw, args.fig_dir, prefixe)
        else:
            lignes += analyser_actif(asset_id, df, args.fig_dir, prefixe)

    colonnes = ["asset", "series", "method", "H", "ci_low", "ci_high", "n", "start", "end",
                "vol_method", "window", "C", "r2_min", "lag_min", "lag_max", "n_sauts", "note"]
    table = pd.DataFrame(lignes).reindex(columns=colonnes)
    table.to_csv(args.out, index=False, float_format="%.4f")
    if not table.empty:
        figure_h_par_methode(table, args.fig_dir / f"{prefixe}_h_par_methode.png")
    print(f"\n{len(table)} lignes -> {args.out}\nFigures -> {args.fig_dir}\n")
    print(resume_markdown(table))
    return table


if __name__ == "__main__":
    main()
