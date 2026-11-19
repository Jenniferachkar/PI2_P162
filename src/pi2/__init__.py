"""Package du PI² P162 : estimation du paramètre de Hurst et autocorrélation.

Organisation (un sous-package par grande partie du projet) :
    pi2.fbm          -> simulation du mouvement brownien fractionnaire (Alexis)
    pi2.estimators   -> estimateurs de H : variations discrètes (Mathias), R/S, GPH, DFA (Rayan)
    pi2.data         -> chargement des données Bloomberg (Jennifer)
    pi2.analysis     -> ACF/PACF (Ilyasse) et Monte Carlo (Alexis)
"""

__version__ = "0.1.0"
