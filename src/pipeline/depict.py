"""2D structure drawings for the results table.

These used to be drawn in the browser by smiles-drawer, on the assumption that
RDKit's drawing code needs the X11 libraries a serverless runtime does not
have. That is only true of the Cairo/PNG backend: `MolDraw2DSVG` is pure C++
and writes SVG without a display, so the drawings can be made here, where the
molecule has already been parsed, instead of shipping a second SMILES parser to
the browser and hoping it agrees with this one.

The carbon skeleton is emitted as `currentColor` so the drawing follows the
page's text colour in both themes. Heteroatom colours are left as RDKit sets
them, because they are the convention a chemist reads the structure by.
"""
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

# RDKit writes the skeleton in pure black; swapping it for `currentColor` is
# what makes one drawing legible on both a light and a dark background.
_BLACK = "#000000"


@lru_cache(maxsize=512)
def svg(smiles, width=152, height=86):
    """An inline-ready SVG of `smiles`, or None if it cannot be parsed."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False          # the table cell shows through
    options.bondLineWidth = 1.2
    options.minFontSize = 8
    options.maxFontSize = 13
    options.padding = 0.04
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()

    markup = drawer.GetDrawingText()
    # The XML prolog is invalid inside an HTML document; the rest is not.
    if markup.startswith("<?xml"):
        markup = markup.split("?>", 1)[1].lstrip()
    return markup.replace(_BLACK, "currentColor")
