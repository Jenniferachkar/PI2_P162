"""Chargement des exports Bloomberg (PX_LAST journalier), rendements et proxys de volatilité.

Responsable : Jennifer. (stub du squelette, le vrai code arrive sur la branche feat/jennifer-data)
"""

from __future__ import annotations

import pandas as pd


def load_bloomberg_csv(path) -> pd.DataFrame:
    """Lit un export Bloomberg -> DataFrame indexé par date (trié), colonne "px_last"."""
    raise NotImplementedError("load_bloomberg_csv : en cours (Jennifer)")


def compute_returns(prices, kind: str = "log") -> pd.Series:
    """Rendements log ou simples à partir des prix."""
    raise NotImplementedError("compute_returns : en cours (Jennifer)")


def volatility_proxies(returns: pd.Series, window: int = 20) -> pd.DataFrame:
    """Proxys de volatilité : colonnes abs_r, r2, rv."""
    raise NotImplementedError("volatility_proxies : en cours (Jennifer)")
