"""Convertit le compte rendu Markdown en Word (.docx) pour l'envoyer au tuteur.

Utilisation (depuis la racine du dépôt) :
    python scripts/build_cr_docx.py                              # reports/CR_2026-12-02.md
    python scripts/build_cr_docx.py reports/CR_2026-12-16.md     # un autre compte rendu

Pourquoi un script maison : pandoc n'est pas installé sur nos PC et on ne
voulait pas dépendre d'un outil en plus. Ici on gère juste le Markdown dont on
a besoin dans nos comptes rendus :
    # titres (niveaux 1 à 3), paragraphes, listes à puces "- ", listes "1. ",
    tableaux "| a | b |", citations "> ", **gras**, *italique* et `code`.
Les cases [À COMPLÉTER ...] sont surlignées en jaune pour qu'on ne les oublie pas.

Limites connues : pas d'images, pas de liens, et un seul niveau de sous-liste
(une ligne "  - ..." indentée devient une puce de niveau 2).
"""

from __future__ import annotations

import datetime
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

RACINE = Path(__file__).resolve().parents[1]
BLEU = RGBColor(0x1F, 0x3A, 0x5F)   # couleur des titres (bleu foncé, sobre)

# repère **gras**, *italique*, `code` et les [À COMPLÉTER ...] / [À VÉRIFIER ...]
MOTIF_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[À (?:COMPLÉTER|VÉRIFIER)[^\]]*\])")


def ajouter_texte(paragraphe, texte: str) -> None:
    """Ajoute du texte à un paragraphe Word en gérant gras / italique / code / à compléter."""
    texte = texte.replace("\\|", "|")   # dans les tableaux on échappe | en \|
    # grâce aux parenthèses dans le motif, split garde aussi les morceaux
    # **gras**, `code`... dans la liste : on les traite un par un
    for morceau in MOTIF_INLINE.split(texte):
        if not morceau:
            continue
        if morceau.startswith("**") and morceau.endswith("**"):
            paragraphe.add_run(morceau[2:-2]).bold = True
        elif morceau.startswith("`") and morceau.endswith("`"):
            run = paragraphe.add_run(morceau[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif morceau.startswith("[À "):
            run = paragraphe.add_run(morceau)
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        # > 2 pour ne pas prendre un "*" tout seul pour de l'italique
        elif morceau.startswith("*") and morceau.endswith("*") and len(morceau) > 2:
            paragraphe.add_run(morceau[1:-1]).italic = True
        else:
            paragraphe.add_run(morceau)


def griser_cellule(cellule, couleur: str = "D9E2F3") -> None:
    """Met un fond de couleur dans une cellule (python-docx n'a pas de fonction pour ça)."""
    tc_pr = cellule._tc.get_or_add_tcPr()
    fond = OxmlElement("w:shd")
    fond.set(qn("w:val"), "clear")
    fond.set(qn("w:color"), "auto")
    fond.set(qn("w:fill"), couleur)
    tc_pr.append(fond)


def ajouter_tableau(doc, lignes_md: list[str]) -> None:
    """Transforme un tableau Markdown (liste de lignes "| a | b |") en tableau Word."""
    def decouper(ligne: str) -> list[str]:
        # on coupe sur les | qui ne sont pas échappés (\|)
        ligne = ligne.strip().strip("|")
        return [c.strip() for c in re.split(r"(?<!\\)\|", ligne)]

    entete = decouper(lignes_md[0])
    # la 2e ligne c'est |---|---| : on la saute
    corps = [decouper(l) for l in lignes_md[2:]]

    table = doc.add_table(rows=1 + len(corps), cols=len(entete))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, titre in enumerate(entete):
        cellule = table.rows[0].cells[j]
        cellule.text = ""
        p = cellule.paragraphs[0]
        ajouter_texte(p, titre)
        for run in p.runs:
            run.bold = True
        griser_cellule(cellule)

    for i, ligne in enumerate(corps, start=1):
        for j in range(len(entete)):
            valeur = ligne[j] if j < len(ligne) else ""
            cellule = table.rows[i].cells[j]
            cellule.text = ""
            ajouter_texte(cellule.paragraphs[0], valeur)

    # police un peu plus petite dans les tableaux pour que ça tienne sur la page
    for ligne in table.rows:
        for cellule in ligne.cells:
            for p in cellule.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9.5)
    doc.add_paragraph()   # un peu d'air après le tableau


def convertir(md_path: Path, docx_path: Path) -> None:
    """Lit le Markdown ligne par ligne et construit le document Word."""
    doc = Document()
    # propriétés du fichier : sinon Word affiche « python-docx » comme auteur
    doc.core_properties.author = "Équipe PI² P162"
    doc.core_properties.title = md_path.stem
    doc.core_properties.comments = ""
    doc.core_properties.last_modified_by = "Équipe PI² P162"
    doc.core_properties.created = doc.core_properties.modified = datetime.datetime.now()

    # style de base : Calibri 11, interligne aéré (le tuteur trouvait le 1er CR difficile à lire)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for niveau in (1, 2, 3):
        style = doc.styles[f"Heading {niveau}"]
        style.font.color.rgb = BLEU
        style.font.name = "Calibri"

    lignes = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    premier_titre = True
    while i < len(lignes):
        ligne = lignes[i]
        brut = ligne.strip()

        if not brut:
            i += 1
            continue

        # --- tableau : on récupère toutes les lignes qui commencent par | ---
        if brut.startswith("|"):
            bloc = []
            while i < len(lignes) and lignes[i].strip().startswith("|"):
                bloc.append(lignes[i])
                i += 1
            ajouter_tableau(doc, bloc)
            continue

        # --- titres ---
        m = re.match(r"^(#{1,3})\s+(.*)", brut)
        if m:
            niveau = len(m.group(1))
            if niveau == 1 and premier_titre:
                # le tout premier titre = titre du document
                titre = doc.add_heading(level=0)
                ajouter_texte(titre, m.group(2))
                premier_titre = False
            else:
                titre = doc.add_heading(level=niveau)
                ajouter_texte(titre, m.group(2))
            i += 1
            continue

        # --- citation (on l'utilise pour les remarques importantes) ---
        if brut.startswith(">"):
            p = doc.add_paragraph(style="Intense Quote")
            ajouter_texte(p, brut.lstrip("> ").strip())
            i += 1
            continue

        # --- listes ---
        if re.match(r"^[-*]\s+", brut):
            # ligne indentée ("  - ...") = sous-liste -> puce de niveau 2
            style = "List Bullet 2" if ligne.startswith(("  ", "\t")) else "List Bullet"
            p = doc.add_paragraph(style=style)
            ajouter_texte(p, re.sub(r"^[-*]\s+", "", brut))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", brut):
            p = doc.add_paragraph(style="List Number")
            ajouter_texte(p, re.sub(r"^\d+\.\s+", "", brut))
            i += 1
            continue

        # --- paragraphe normal : on recolle les lignes qui se suivent ---
        # (en Markdown un retour à la ligne simple ne coupe pas le paragraphe,
        # mais dans l'en-tête on veut garder les lignes séparées, donc on fait
        # un saut de ligne Word entre elles)
        p = doc.add_paragraph()
        ajouter_texte(p, brut)
        i += 1
        while i < len(lignes):
            suivante = lignes[i].strip()
            if not suivante or re.match(r"^(#|\||>|[-*]\s|\d+\.\s)", suivante):
                break
            p.add_run().add_break()
            ajouter_texte(p, suivante)
            i += 1

    doc.save(docx_path)


def main(argv: list[str] | None = None) -> Path:
    argv = sys.argv[1:] if argv is None else argv
    md_path = Path(argv[0]) if argv else RACINE / "reports" / "CR_2026-12-02.md"
    docx_path = md_path.with_suffix(".docx")
    convertir(md_path, docx_path)
    print(f"Document Word écrit : {docx_path}")
    return docx_path


if __name__ == "__main__":
    main()
