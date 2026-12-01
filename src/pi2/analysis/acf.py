"""Analyse de l'autocorrélation — contribution Ilyasse Dounia."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from matplotlib.figure import Figure


def _center(x: np.ndarray) -> np.ndarray:
    """Valide et centre une série non constante."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Série unidimensionnelle finie de taille >= 2 requise')
    y = x - x.mean()
    if not np.any(y):
        raise ValueError('Autocorrélation indéfinie pour une série constante')
    return y


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    """ACF empirique normalisée par la somme totale des carrés, lag zéro inclus."""
    y = _center(x)
    if not isinstance(nlags, (int, np.integer)) or not 0 <= nlags < len(y):
        raise ValueError('nlags doit être entier entre 0 et n-1')
    return np.array([np.dot(y[:len(y)-k], y[k:]) / np.dot(y, y) for k in range(nlags+1)])


def pacf(x: np.ndarray, nlags: int) -> np.ndarray:
    """PACF par récursion de Durbin-Levinson (Yule-Walker non ajusté)."""
    rho = acf(x, nlags)
    out = np.ones(nlags+1)
    phi = np.empty(0)
    variance = 1.0
    for k in range(1, nlags+1):
        if variance <= np.finfo(float).eps:
            raise ValueError('Système de Yule-Walker quasi singulier')
        a = (rho[k] - np.dot(phi, rho[1:k][::-1])) / variance
        phi = np.r_[phi - a * phi[::-1], a]
        variance *= 1-a*a
        out[k] = a
    return out


def confidence_band(n: int, alpha: float = 0.05) -> float:
    """Demi-largeur asymptotique ponctuelle sous bruit blanc."""
    if not isinstance(n, (int, np.integer)) or n <= 0 or not 0 < alpha < 1:
        raise ValueError('n positif et 0 < alpha < 1 requis')
    return float(norm.ppf(1-alpha/2)/np.sqrt(n))


def ljung_box(x: np.ndarray, lags) -> pd.DataFrame:
    """Test conjoint de Ljung-Box ; entier = tous les retards de 1 à lags."""
    ks = np.arange(1, lags+1) if isinstance(lags, (int, np.integer)) else np.asarray(lags)
    if ks.ndim != 1 or not ks.size or ks.dtype.kind not in 'iu' or np.any(ks < 1):
        raise ValueError('Retards entiers strictement positifs requis')
    n = len(x)
    r = acf(x, int(ks.max()))[1:]
    q = n*(n+2)*np.cumsum(r*r/(n-np.arange(1,len(r)+1)))
    return pd.DataFrame({'lb_stat':q[ks-1], 'lb_pvalue':chi2.sf(q[ks-1],ks)}, index=pd.Index(ks,name='lag'))


def plot_acf_pacf(x: np.ndarray, nlags: int, title: str) -> Figure:
    """Trace les corrélations et les bandes ponctuelles à 95 %, hors lag zéro."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9,6), layout='constrained')
    b = confidence_band(len(x))
    for ax, values, label in zip(axes, (acf(x,nlags),pacf(x,nlags)), ('ACF','PACF')):
        ax.stem(np.arange(1,nlags+1),values[1:])
        ax.axhspan(-b,b,alpha=.15,color='gray',label='Bande ponctuelle 95 %')
        ax.axhline(0,color='black',linewidth=.7)
        ax.set(xlabel='Retard (observations)',ylabel=label)
        ax.legend(loc='best')
    fig.suptitle(title)
    return fig
