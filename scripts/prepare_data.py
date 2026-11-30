"""Transforme tous les exports Bloomberg de data/raw/ en séries propres dans data/processed/.

Utilisation (depuis la racine du dépôt) :
    python scripts/prepare_data.py
    python scripts/prepare_data.py --window 20 --kind log

Pour chaque fichier data/raw/<nom>.csv (ou .xlsx) on écrit data/processed/<nom>.csv
avec les colonnes :
    px_last    prix de clôture
    log_price  ln(px_last) -> c'est la "trajectoire" x pour les estimateurs de Mathias
    r          rendement (log par défaut) -> les "incréments" pour Rayan et Ilyasse
    abs_r, r2, rv  proxys de volatilité
+ un fichier data/processed/summary.csv qui résume toutes les séries (dates, nb de points...).

Rappel : data/raw et data/processed sont dans le .gitignore, rien ne part sur GitHub.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# racine du dépôt = le dossier au-dessus de scripts/ (pas de chemin absolu en dur)
RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))   # pour pouvoir importer pi2 sans pip install -e .

from pi2.data.bloomberg import compute_returns, load_bloomberg_csv, volatility_proxies  # noqa: E402

EXTENSIONS = {".csv", ".txt", ".xlsx", ".xls"}


def preparer_une_serie(chemin: Path, window: int = 20, kind: str = "log") -> pd.DataFrame:
    """Charge un fichier brut et renvoie le tableau complet (prix, rendements, proxys)."""
    prix = load_bloomberg_csv(chemin)
    r = compute_returns(prix, kind=kind)
    proxys = volatility_proxies(r, window=window)

    # on recolle tout sur l'index des prix. Le 1er jour n'a pas de rendement -> NaN,
    # on le garde quand même pour ne pas perdre le premier prix.
    table = prix.copy()
    table["log_price"] = np.log(table["px_last"])
    table = table.join(r).join(proxys)
    return table


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Prépare les séries Bloomberg journalières")
    parser.add_argument("--raw", type=Path, default=RACINE / "data" / "raw", help="dossier des exports bruts")
    parser.add_argument("--out", type=Path, default=RACINE / "data" / "processed", help="dossier de sortie")
    parser.add_argument("--window", type=int, default=20, help="fenêtre de la variance réalisée (jours)")
    parser.add_argument("--kind", choices=["log", "simple"], default="log", help="type de rendement")
    args = parser.parse_args(argv)

    fichiers = sorted(p for p in args.raw.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not fichiers:
        print(f"Aucun fichier dans {args.raw}. Il faut d'abord exporter les données depuis Bloomberg.")
        return pd.DataFrame()

    args.out.mkdir(parents=True, exist_ok=True)
    resume = []
    for chemin in fichiers:
        # un fichier cassé ne doit pas empêcher de traiter les autres
        try:
            table = preparer_une_serie(chemin, window=args.window, kind=args.kind)
        except Exception as e:  # on veut vraiment tout attraper ici pour continuer la boucle
            print(f"[ERREUR] {chemin.name} : {e}")
            resume.append({"serie": chemin.stem, "statut": f"erreur : {e}"})
            continue

        table.to_csv(args.out / f"{chemin.stem}.csv", index_label="date")

        # petit résumé pour vérifier d'un coup d'oeil que l'export est correct
        # (10 ans de données journalières ~ 2500 points)
        r = table["r"].dropna()
        resume.append({
            "serie": chemin.stem,
            "statut": "ok",
            "debut": table.index.min().date(),
            "fin": table.index.max().date(),
            "n_prix": len(table),
            "n_annees": round((table.index.max() - table.index.min()).days / 365.25, 1),
            "r_moyen": r.mean(),
            "r_ecart_type": r.std(),
            "r_min": r.min(),
            "r_max": r.max(),
        })
        print(f"[ok] {chemin.name} -> {len(table)} jours ({table.index.min().date()} -> {table.index.max().date()})")

    resume = pd.DataFrame(resume)
    resume.to_csv(args.out / "summary.csv", index=False)
    print(f"\nRésumé écrit dans {args.out / 'summary.csv'}")
    return resume


if __name__ == "__main__":
    main()
