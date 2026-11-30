"""Tests du module pi2.data.bloomberg (Jennifer).

On n'a pas le droit de mettre les vraies données Bloomberg dans git, donc on
fabrique des petits fichiers "faux" dans un dossier temporaire (tmp_path est
fourni par pytest et supprimé après le test). Chaque fichier imite un format
d'export qu'on peut rencontrer en salle Bloomberg.
"""

import numpy as np
import pandas as pd
import pytest

from pi2.data.bloomberg import compute_returns, load_bloomberg_csv, volatility_proxies


def ecrire(tmp_path, nom, contenu, encodage="utf-8"):
    """Petit helper : écrit un fichier texte dans le dossier temporaire."""
    chemin = tmp_path / nom
    chemin.write_text(contenu, encoding=encodage)
    return chemin


# ---------------------------------------------------------------------------
# load_bloomberg_csv
# ---------------------------------------------------------------------------

def test_csv_simple(tmp_path):
    # le cas le plus simple : format anglais, séparateur virgule, dates ISO
    f = ecrire(tmp_path, "spx.csv", "Date,PX_LAST\n2024-01-02,4742.83\n2024-01-03,4704.81\n2024-01-04,4688.68\n")
    df = load_bloomberg_csv(f)

    assert list(df.columns) == ["px_last"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "date"
    assert len(df) == 3
    assert df["px_last"].dtype == float
    assert df.loc["2024-01-03", "px_last"] == pytest.approx(4704.81)


def test_csv_format_francais(tmp_path):
    # export sur un PC en français : ";" comme séparateur, virgule décimale,
    # dates jour/mois/année. Le 01/02 doit être compris comme 1er février.
    f = ecrire(tmp_path, "cac.csv", "Date;PX_LAST\n31/01/2024;7656,75\n01/02/2024;7588,75\n")
    df = load_bloomberg_csv(f)

    assert df.index[0] == pd.Timestamp("2024-01-31")
    assert df.index[1] == pd.Timestamp("2024-02-01")
    assert df["px_last"].tolist() == pytest.approx([7656.75, 7588.75])


def test_na_doublons_et_desordre(tmp_path):
    # un fichier "sale" : lignes dans le désordre, un jour en double,
    # des #N/A (jour férié) et une case vide
    contenu = (
        "Date,PX_LAST\n"
        "2024-01-05,103\n"
        "2024-01-02,100\n"
        "2024-01-03,#N/A N/A\n"
        "2024-01-04,\n"
        "2024-01-02,101\n"      # doublon du 02/01 -> on garde la dernière valeur (101)
        "2024-01-08,104.5\n"
    )
    df = load_bloomberg_csv(ecrire(tmp_path, "sale.csv", contenu))

    assert df.index.is_monotonic_increasing        # trié
    assert not df.index.duplicated().any()          # plus de doublon
    assert df["px_last"].notna().all()              # plus de NA
    assert df.index.tolist() == [pd.Timestamp(d) for d in ["2024-01-02", "2024-01-05", "2024-01-08"]]
    assert df.loc["2024-01-02", "px_last"] == 101


def test_entete_bloomberg_au_dessus(tmp_path):
    # Bloomberg met souvent quelques lignes d'info avant le tableau.
    # Elles ont moins de colonnes que le tableau : il ne faut perdre aucune ligne de données.
    contenu = (
        "Security\n"
        "AAPL US Equity\n"
        "Start Date,02/01/2024\n"
        "\n"
        "Date,PX_LAST\n"
        "02/01/2024,185.64\n"
        "03/01/2024,184.25\n"
        "04/01/2024,181.91\n"
    )
    df = load_bloomberg_csv(ecrire(tmp_path, "aapl.csv", contenu))
    assert len(df) == 3
    assert df["px_last"].iloc[-1] == pytest.approx(181.91)


def test_milliers_et_tabulation(tmp_path):
    # séparateur tabulation + séparateur de milliers dans les deux conventions
    contenu = "Date\tPX_LAST\n2024-01-02\t1,234.50\n2024-01-03\t1.240,25\n"
    df = load_bloomberg_csv(ecrire(tmp_path, "tab.txt", contenu))
    assert df["px_last"].tolist() == pytest.approx([1234.50, 1240.25])


def test_nom_colonne_last_price(tmp_path):
    # certains exports s'appellent "Last Price" au lieu de PX_LAST
    f = ecrire(tmp_path, "lp.csv", "Dates,Last Price\n2024-01-02,10\n2024-01-03,11\n")
    assert load_bloomberg_csv(f)["px_last"].tolist() == [10.0, 11.0]


def test_plusieurs_titres_dans_le_meme_fichier(tmp_path):
    # export BDH avec 2 titres côte à côte : on doit prendre le premier
    contenu = (
        "Date,PX_LAST,,Date,PX_LAST\n"
        "2024-01-02,100,,2024-01-02,50\n"
        "2024-01-03,101,,2024-01-03,51\n"
    )
    df = load_bloomberg_csv(ecrire(tmp_path, "deux.csv", contenu))
    assert df["px_last"].tolist() == [100.0, 101.0]


def test_xlsx(tmp_path):
    # même chose mais en Excel, avec une ligne d'en-tête Bloomberg au-dessus
    f = tmp_path / "spx.xlsx"
    feuille = pd.DataFrame(
        [
            ["SPX Index", None],
            ["Date", "PX_LAST"],
            [pd.Timestamp("2024-01-03"), 4704.81],
            [pd.Timestamp("2024-01-02"), 4742.83],
        ]
    )
    feuille.to_excel(f, header=False, index=False)
    df = load_bloomberg_csv(f)

    assert df.index[0] == pd.Timestamp("2024-01-02")   # bien retrié
    assert df["px_last"].tolist() == pytest.approx([4742.83, 4704.81])


def test_csv_latin1(tmp_path):
    # vieux export Windows encodé en latin-1 avec un accent dans l'en-tête
    contenu = "Données de clôture\nDate;PX_LAST\n02/01/2024;100,5\n"
    df = load_bloomberg_csv(ecrire(tmp_path, "latin.csv", contenu, encodage="latin-1"))
    assert df["px_last"].iloc[0] == pytest.approx(100.5)


def test_erreurs(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bloomberg_csv(tmp_path / "existe_pas.csv")
    # pas de colonne Date du tout
    with pytest.raises(ValueError):
        load_bloomberg_csv(ecrire(tmp_path, "nodate.csv", "Jour,Prix\n1,2\n"))
    # que des #N/A -> rien d'exploitable
    with pytest.raises(ValueError):
        load_bloomberg_csv(ecrire(tmp_path, "na.csv", "Date,PX_LAST\n2024-01-02,#N/A\n"))


# ---------------------------------------------------------------------------
# compute_returns
# ---------------------------------------------------------------------------

@pytest.fixture
def prix():
    idx = pd.date_range("2024-01-01", periods=4, freq="B", name="date")
    return pd.DataFrame({"px_last": [100.0, 110.0, 99.0, 99.0]}, index=idx)


def test_rendements_log(prix):
    r = compute_returns(prix, kind="log")
    # une valeur de moins que les prix (pas de rendement le 1er jour)
    assert len(r) == 3
    assert r.index[0] == prix.index[1]
    assert r.iloc[0] == pytest.approx(np.log(110 / 100))
    assert r.iloc[2] == pytest.approx(0.0)
    # propriété pratique : la somme des log-rendements = log(P_fin / P_début)
    assert r.sum() == pytest.approx(np.log(99 / 100))


def test_rendements_simples(prix):
    r = compute_returns(prix["px_last"], kind="simple")   # marche aussi avec une Series
    assert r.tolist() == pytest.approx([0.10, -0.10, 0.0])


def test_rendements_erreurs(prix):
    with pytest.raises(ValueError):
        compute_returns(prix, kind="mauvais")
    negatif = prix.copy()
    negatif.iloc[1, 0] = -5.0
    with pytest.raises(ValueError):
        compute_returns(negatif, kind="log")


# ---------------------------------------------------------------------------
# volatility_proxies
# ---------------------------------------------------------------------------

def test_proxys_volatilite():
    rng = np.random.default_rng(42)   # graine fixée -> test reproductible
    r = pd.Series(rng.normal(0, 0.01, 50), index=pd.date_range("2024-01-01", periods=50, freq="B"))
    v = volatility_proxies(r, window=5)

    assert list(v.columns) == ["abs_r", "r2", "rv"]
    assert v.index.equals(r.index)
    assert (v["abs_r"] >= 0).all()
    assert np.allclose(v["r2"], r**2)
    # les 4 premières valeurs de rv n'ont pas assez d'historique
    assert v["rv"].iloc[:4].isna().all()
    # rv au jour 10 = somme des r² des jours 6 à 10 (on recalcule "à la main")
    assert v["rv"].iloc[9] == pytest.approx((r.iloc[5:10] ** 2).sum())


def test_proxys_window_invalide():
    r = pd.Series([0.01, -0.02, 0.03])
    with pytest.raises(ValueError):
        volatility_proxies(r, window=0)


# ---------------------------------------------------------------------------
# script scripts/prepare_data.py
# ---------------------------------------------------------------------------

def test_script_prepare_data(tmp_path):
    # on lance le script sur un faux dossier raw/ avec un bon fichier et un fichier cassé
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data", script)
    prepare_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_data)

    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    lignes = "\n".join(f"{d.date()},{100 + i}" for i, d in enumerate(pd.date_range("2024-01-01", periods=30, freq="B")))
    (raw / "bon.csv").write_text("Date,PX_LAST\n" + lignes + "\n", encoding="utf-8")
    (raw / "casse.csv").write_text("rien,a,voir\n1,2,3\n", encoding="utf-8")

    resume = prepare_data.main(["--raw", str(raw), "--out", str(out), "--window", "5"])

    # le fichier cassé est signalé mais n'arrête pas le script
    assert set(resume["statut"].str[:6]) == {"ok", "erreur"}
    table = pd.read_csv(out / "bon.csv", index_col="date", parse_dates=True)
    assert list(table.columns) == ["px_last", "log_price", "r", "abs_r", "r2", "rv"]
    assert len(table) == 30
    assert np.isnan(table["r"].iloc[0])                       # pas de rendement le 1er jour
    assert table["r"].iloc[1] == pytest.approx(np.log(101 / 100))
    assert (out / "summary.csv").exists()
