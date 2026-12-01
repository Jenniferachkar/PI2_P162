"""Télécharge des prix journaliers GRATUITS (Yahoo Finance) dans data/raw/.

On n'a pas encore pu faire l'export Bloomberg, donc en attendant on développe et
on teste tout sur des données publiques. On a décidé en équipe que les vraies
données Bloomberg seraient pour la prochaine réunion.

Utilisation (depuis la racine du dépôt) :
    python scripts/download_free_data.py               # les 5 séries par défaut, 10 ans
    python scripts/download_free_data.py --range 5y

Chaque fichier est écrit au même format qu'un export Bloomberg (colonnes Date
et PX_LAST, avec une ligne "Source" au-dessus). Comme ça, le reste du code
(load_bloomberg_csv, prepare_data.py, les scripts des autres) marche sans rien
changer, et le jour où on a Bloomberg on remplace juste les fichiers.
Les noms finissent par "_yahoo" pour qu'on voie toujours d'où viennent les
chiffres (et pour le signaler dans le compte rendu).

Rappel : data/raw est dans le .gitignore, ces fichiers ne vont pas sur GitHub.
Chacun relance le script chez lui.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

# ticker Yahoo -> nom du fichier. 3 indices + 2 actions, un peu comme ce qu'on
# avait prévu de prendre sur Bloomberg (SPX Index, CAC Index, SX5E Index...)
SERIES = {
    "^GSPC": "SPX_yahoo",        # S&P 500
    "^FCHI": "CAC40_yahoo",      # CAC 40
    "^STOXX50E": "SX5E_yahoo",   # Euro Stoxx 50
    "AAPL": "AAPL_yahoo",        # Apple
    "MC.PA": "LVMH_yahoo",       # LVMH
}

# l'API "chart" de Yahoo répond sans compte (l'ancienne API "download" demande
# maintenant d'être connecté, ça ne marche plus)
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={periode}&interval=1d"


def telecharger(ticker: str, periode: str = "10y") -> list[tuple[str, float]]:
    """Renvoie la liste (date, prix) d'un ticker Yahoo, du plus ancien au plus récent.

    On prend le prix AJUSTÉ (adjclose) : sinon un split d'action crée un faux
    rendement énorme (Apple a divisé son action par 4 en 2020, ça ferait -75 %
    en un jour). Pour les indices, ajusté = normal, ça ne change rien.
    """
    requete = urllib.request.Request(
        URL.format(ticker=urllib.request.quote(ticker), periode=periode),
        headers={"User-Agent": "Mozilla/5.0"},   # sans ça Yahoo refuse la requête
    )
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        donnees = json.load(reponse)["chart"]["result"][0]

    horodatages = donnees["timestamp"]
    prix = donnees["indicators"]["adjclose"][0]["adjclose"]

    lignes = []
    for t, p in zip(horodatages, prix):
        if p is None:          # jour sans cotation renvoyé quand même par Yahoo
            continue
        # Yahoo donne un timestamp unix (en secondes, UTC). L'heure dépend de la
        # place de cotation, mais on ne garde que la date.
        jour = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
        lignes.append((jour, float(p)))
    return lignes


def ecrire_format_bloomberg(chemin: Path, ticker: str, lignes: list[tuple[str, float]]) -> None:
    """Écrit le CSV comme un export Bloomberg : ligne Source, puis Date,PX_LAST."""
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        f.write(f"Source,Yahoo Finance {ticker} (adjclose) - donnees gratuites en attendant Bloomberg\n")
        f.write("Date,PX_LAST\n")
        for jour, p in lignes:
            f.write(f"{jour},{p:.6f}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Télécharge des prix journaliers gratuits (Yahoo)")
    parser.add_argument("--out", type=Path, default=RACINE / "data" / "raw", help="dossier de sortie")
    parser.add_argument("--range", dest="periode", default="10y", help="période Yahoo : 5y, 10y, max...")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    for ticker, nom in SERIES.items():
        try:
            lignes = telecharger(ticker, args.periode)
        except Exception as e:   # pas de réseau, ticker changé... on passe au suivant
            print(f"[ERREUR] {ticker} : {e}")
            continue
        ecrire_format_bloomberg(args.out / f"{nom}.csv", ticker, lignes)
        print(f"[ok] {ticker} -> {nom}.csv ({len(lignes)} jours, {lignes[0][0]} -> {lignes[-1][0]})")
        time.sleep(1)   # on évite d'envoyer toutes les requêtes d'un coup
    print("\nEnsuite : python scripts/prepare_data.py")


if __name__ == "__main__":
    main()
