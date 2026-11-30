"""Test du squelette : on vérifie que tous les modules existent et que les
fonctions ont bien les noms/arguments du contrat d'interface.

Le but c'est que si quelqu'un renomme une fonction ou change un argument par
erreur, le test casse tout de suite (et les autres ne se retrouvent pas avec du
code qui ne marche plus).
"""

import importlib
import inspect

import pytest

# contrat d'interface : module -> {fonction: liste des arguments dans l'ordre}
CONTRAT = {
    "pi2.fbm.simulation": {
        "simulate_fbm": ["n", "H", "C", "seed"],
    },
    "pi2.estimators.discrete_variations": {
        "s_n": ["x", "a", "m"],
        "pi0": ["H", "N", "filt"],
        "estimate_H_known_scale": ["x", "filt"],
        "estimate_H_C": ["x", "filt", "M", "weighted"],
    },
    "pi2.estimators.benchmarks": {
        "hurst_rs": ["increments", "modified", "q"],
        "hurst_gph": ["increments", "power"],
        "hurst_dfa": ["increments"],
    },
    "pi2.data.bloomberg": {
        "load_bloomberg_csv": ["path"],
        "compute_returns": ["prices", "kind"],
        "volatility_proxies": ["returns", "window"],
    },
    "pi2.analysis.acf": {
        "acf": ["x", "nlags"],
        "pacf": ["x", "nlags"],
        "confidence_band": ["n", "alpha"],
        "ljung_box": ["x", "lags"],
        "plot_acf_pacf": ["x", "nlags", "title"],
    },
    "pi2.analysis.montecarlo": {
        "monte_carlo": ["estimator_fn", "H_list", "N_list", "n_rep", "seed"],
    },
}

# on "aplatit" le dico pour avoir un test par fonction (plus lisible dans pytest)
CAS = [(mod, fn, args) for mod, fns in CONTRAT.items() for fn, args in fns.items()]


@pytest.mark.parametrize("module_name", list(CONTRAT))
def test_module_importable(module_name):
    # si ça plante ici c'est qu'il y a une erreur de syntaxe ou un import cassé
    importlib.import_module(module_name)


@pytest.mark.parametrize("module_name,fn_name,args_attendus", CAS)
def test_signature_respecte_le_contrat(module_name, fn_name, args_attendus):
    module = importlib.import_module(module_name)
    assert hasattr(module, fn_name), f"{fn_name} manque dans {module_name}"
    fn = getattr(module, fn_name)
    # on regarde seulement les premiers arguments : chacun peut en ajouter
    # d'autres à la fin (optionnels) sans casser le contrat
    params = list(inspect.signature(fn).parameters)
    assert params[: len(args_attendus)] == args_attendus


def test_filtres_coeurjolly():
    # les deux filtres du tuteur, a1 = (-1, 1) et a2 = (-1, 2, -1)
    from pi2.estimators.discrete_variations import FILTERS

    assert list(FILTERS["a1"]) == [-1.0, 1.0]
    assert list(FILTERS["a2"]) == [-1.0, 2.0, -1.0]
    # un filtre d'ordre p >= 1 doit avoir une somme nulle (moment d'ordre 0)
    assert FILTERS["a1"].sum() == 0
    assert FILTERS["a2"].sum() == 0
