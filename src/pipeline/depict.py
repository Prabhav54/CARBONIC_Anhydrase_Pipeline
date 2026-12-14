"""2D structure drawings for the results table.

RDKit's own drawer cannot be used here. `rdkit.Chem.Draw.rdMolDraw2D` links
libXrender, libX11 and libXext, which the serverless runtime does not carry, so
importing it there fails outright -- the original code comment about X11 was
right, even though the reason is the compiled extension's linkage rather than
the Cairo backend. Shipping six X11 libraries to draw a thumbnail is a worse
trade than drawing it here.

What RDKit *can* do without a display is the hard part: `rdDepictor` computes
the 2D layout and links no X11 at all. So the coordinates come from RDKit and
this module turns them into SVG, which also means the drawing can follow the
page's theme. The carbon skeleton is emitted as `currentColor`; heteroatoms
keep conventional element colours, chosen to stay legible on both a light and a
dark background.

Drawing it in the browser was the other option, and it was what the app used to
do. That path is what left every molecule showing its raw SMILES string
instead: smiles-drawer 2.1.7 throws inside `Drawer.draw`, `parse` catches it,
and the error callback fires. Doing it here needs no second SMILES parser and
no CDN, and what is drawn is the same molecule object the model scored.
"""
import math
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import rdDepictor

# Conventional element colours, picked to hold up on white and on dark navy.
# Carbon is absent on purpose: it inherits the page's text colour.
ELEMENT_COLOURS = {
    "N": "#3b82f6", "O": "#ef4444", "S": "#c58a09", "P": "#ea580c",
    "F": "#16a34a", "Cl": "#16a34a", "Br": "#b45309", "I": "#7c3aed",
    "Zn": "#d79214", "B": "#d97706", "Se": "#ca8a04",
}

_FONT = ("ui-sans-serif, -apple-system, 'Segoe UI', Roboto, Helvetica, "
         "Arial, sans-serif")


def _escape(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _label_for(atom):
    """The text to draw at an atom, or None to leave the vertex bare.

    Carbon is left bare, as it is in every structural formula, unless it
    carries a charge or an isotope that the reader would otherwise miss.
    """
    symbol = atom.GetSymbol()
    charge = atom.GetFormalCharge()
    if symbol == "C" and not charge and not atom.GetIsotope():
        return None

    hydrogens = atom.GetTotalNumHs()
    text = symbol
    if hydrogens == 1:
        text += "H"
    elif hydrogens > 1:
        text += f"H{hydrogens}"
    if charge:
        sign = "+" if charge > 0 else "−"
        text += sign if abs(charge) == 1 else f"{abs(charge)}{sign}"
    return text


def _ring_side(mol, conformer, begin, end):
    """A point the double bond's second line should lean towards.

    For a bond inside a ring that is the ring's centre, which is how a chemist
    expects to see it drawn. Outside a ring there is no preferred side.
    """
    info = mol.GetRingInfo()
    for ring in info.AtomRings():
        if begin in ring and end in ring:
            xs = [conformer.GetAtomPosition(i).x for i in ring]
            ys = [conformer.GetAtomPosition(i).y for i in ring]
            return sum(xs) / len(ring), sum(ys) / len(ring)
    return None


@lru_cache(maxsize=512)
def svg(smiles, width=152, height=86):
    """An inline-ready SVG of `smiles`, or None if it cannot be parsed."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    # Kekulised, so aromatic rings are drawn as alternating double bonds
    # rather than as a convention the reader has to supply.
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        pass

    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    conformer = mol.GetConformer()
    points = [conformer.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]

    pad = 9.0
    xs, ys = [p.x for p in points], [p.y for p in points]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    usable_w, usable_h = width - 2 * pad, height - 2 * pad
    scale = min(usable_w / span_x if span_x > 1e-6 else usable_w,
                usable_h / span_y if span_y > 1e-6 else usable_h, 34.0)
    mid_x, mid_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def place(point):
        # SVG's y grows downward; a chemical drawing's grows upward.
        return (width / 2 + (point.x - mid_x) * scale,
                height / 2 - (point.y - mid_y) * scale)

    screen = [place(p) for p in points]
    labels = [_label_for(atom) for atom in mol.GetAtoms()]

    font_size = max(7.0, min(11.0, scale * 0.42))
    # How far a bond stops short of a labelled atom, so the line does not run
    # underneath the text.
    def clearance(index):
        label = labels[index]
        if not label:
            return 0.0
        return font_size * (0.42 + 0.26 * len(label))

    line_width = max(1.0, min(1.6, scale * 0.055))
    parts = []

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        (x1, y1), (x2, y2) = screen[i], screen[j]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy) or 1.0
        ux, uy = dx / length, dy / length

        start = min(clearance(i), length * 0.4)
        end = min(clearance(j), length * 0.4)
        ax, ay = x1 + ux * start, y1 + uy * start
        bx, by = x2 - ux * end, y2 - uy * end

        order = bond.GetBondType()
        gap = max(1.6, scale * 0.085)
        px, py = -uy, ux  # unit normal

        if order == Chem.BondType.DOUBLE:
            centre = _ring_side(mol, conformer, i, j)
            if centre is not None:
                cx, cy = place(Chem.rdGeometry.Point3D(centre[0], centre[1], 0.0))
                # Point the offset at the ring centre.
                if (cx - ax) * px + (cy - ay) * py < 0:
                    px, py = -px, -py
                parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}"/>')
                inset = length * 0.12
                parts.append(
                    f'<line x1="{ax + px * gap + ux * inset:.1f}" y1="{ay + py * gap + uy * inset:.1f}"'
                    f' x2="{bx + px * gap - ux * inset:.1f}" y2="{by + py * gap - uy * inset:.1f}"/>')
            else:
                half = gap / 2
                for sign in (1, -1):
                    parts.append(
                        f'<line x1="{ax + px * half * sign:.1f}" y1="{ay + py * half * sign:.1f}"'
                        f' x2="{bx + px * half * sign:.1f}" y2="{by + py * half * sign:.1f}"/>')
        elif order == Chem.BondType.TRIPLE:
            for sign in (0, 1, -1):
                parts.append(
                    f'<line x1="{ax + px * gap * sign:.1f}" y1="{ay + py * gap * sign:.1f}"'
                    f' x2="{bx + px * gap * sign:.1f}" y2="{by + py * gap * sign:.1f}"/>')
        else:
            parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}"/>')

    bonds = (f'<g stroke="currentColor" stroke-width="{line_width:.2f}" '
             f'stroke-linecap="round">{"".join(parts)}</g>')

    texts = []
    for index, label in enumerate(labels):
        if not label:
            continue
        x, y = screen[index]
        colour = ELEMENT_COLOURS.get(mol.GetAtomWithIdx(index).GetSymbol(), "currentColor")
        texts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{font_size:.1f}"'
            f' text-anchor="middle" dominant-baseline="central">{_escape(label)}</text>')

    atoms = (f'<g font-family="{_FONT}" font-weight="600">{"".join(texts)}</g>'
             if texts else "")

    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
            f' width="{width}" height="{height}" role="presentation">'
            f'{bonds}{atoms}</svg>')
