"""Sensibilité de cv3 / cv4 au nombre de dilatations M.

Responsable : Mathias.

Les estimateurs 3 et 4 de Coeurjolly régressent log S_N(a^m) sur log m pour
m = 1..M. Sur un fBm exact, M change peu le résultat (la droite est exacte à
toutes les échelles). Sur des séries de marché, qui ne sont pas des fBm
(volatilité qui varie lentement, queues lourdes), la pente dépend de la plage
d'échelles regardée : M est alors un vrai choix de modélisation.

``sensitivity_M`` calcule H (et C) pour une série et M = 2..10 ; ``plot_sensitivity_M``
trace le résultat pour justifier la valeur retenue dans le pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from pi2.estimators.api import _nettoyer, _trajectoire_depuis_increments
from pi2.estimators.discrete_variations import estimate_H_C

M_MIN, M_MAX = 2, 10
M_DEFAUT = 5


def sensitivity_M(
    x,
    input: str = "increments",
    Ms: Iterable[int] = range(M_MIN, M_MAX + 1),
    filters: Iterable[str] = ("a1", "a2"),
    weighted: bool = False,
    center: bool = True,
) -> pd.DataFrame:
    """H et C de cv3 (a1) et cv4 (a2) pour chaque M.

    Paramètres
    ----------
    x, input, center : comme dans ``estimate_hurst`` (trajectoire ou incréments)
    Ms : valeurs de M à essayer (entiers >= 2)
    filters : "a1" (cv3), "a2" (cv4) ou les deux
    weighted : régression pondérée

    Retour
    ------
    DataFrame, une ligne par (M, filtre), colonnes M, filt, method, H, C.
    Les cas où l'estimation est impossible (série trop courte pour ce M, S_N
    nul) donnent NaN plutôt qu'une exception.
    """
    x = _nettoyer(x, input)
    chemin = x if input == "path" else _trajectoire_depuis_increments(x, center)
    lignes = []
    for filt in filters:
        for M in Ms:
            try:
                H, C = estimate_H_C(chemin, filt, M=int(M), weighted=weighted)
            except ValueError:
                H = C = float("nan")
            lignes.append(
                {"M": int(M), "filt": filt, "method": "cv3" if filt == "a1" else "cv4", "H": H, "C": C}
            )
    return pd.DataFrame(lignes, columns=["M", "filt", "method", "H", "C"])


def plot_sensitivity_M(
    resultats: Mapping[str, pd.DataFrame],
    chemin: str | Path,
    vraies_valeurs: Mapping[str, float] | None = None,
    titre: str = "Sensibilité de cv3 / cv4 au nombre de dilatations M",
) -> Path:
    """Figure : un panneau par série, H en fonction de M, cv3 (cercles) et cv4 (carrés).

    ``resultats`` : dict nom de série -> DataFrame de ``sensitivity_M``.
    ``vraies_valeurs`` : H vrai (pointillés) pour les séries simulées.
    Lisible en noir et blanc : les deux filtres se distinguent par le motif.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vraies_valeurs = vraies_valeurs or {}
    k = len(resultats)
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.6), sharey=False, squeeze=False)
    style = {"a1": ("o-", "#0072B2", "cv3 (a1)"), "a2": ("s--", "#D55E00", "cv4 (a2)")}
    for ax, (nom, df) in zip(axes[0], resultats.items()):
        for filt, (fmt, couleur, label) in style.items():
            d = df[df["filt"] == filt]
            if len(d):
                ax.plot(d["M"], d["H"], fmt, color=couleur, label=label, markersize=4)
        if nom in vraies_valeurs:
            ax.axhline(vraies_valeurs[nom], color="k", ls=":", lw=1, label="H vrai")
        ax.axvline(M_DEFAUT, color="grey", lw=0.8, alpha=0.6)
        # échelle verticale d'au moins 0,2 : sinon une variation de 0,02 paraît énorme
        valeurs = df["H"].to_numpy(float)
        valeurs = valeurs[np.isfinite(valeurs)]
        if valeurs.size:
            milieu = 0.5 * (valeurs.min() + valeurs.max())
            demi = max(0.1, 0.55 * (valeurs.max() - valeurs.min()))
            ax.set_ylim(milieu - demi, milieu + demi)
        ax.set_title(nom, fontsize=9)
        ax.set_xlabel("M")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("H estimé")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(titre, fontsize=10)
    fig.tight_layout()
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    return chemin
