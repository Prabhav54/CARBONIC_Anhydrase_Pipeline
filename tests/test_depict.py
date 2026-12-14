"""Tests for the 2D structure drawings.

The constraint these exist to protect is not obvious from the code: the
serverless runtime has no X11 libraries, and `rdkit.Chem.Draw.rdMolDraw2D`
links libXrender, libX11 and libXext. Importing it there raises ImportError at
module import time, which takes the whole app down with
FUNCTION_INVOCATION_FAILED rather than degrading. So the drawing code must
never reach for it, and the test below enforces that by making the module
unimportable while depict does its work.
"""
import sys

import pytest

from src.pipeline import depict

ACETAZOLAMIDE = "CC(=O)Nc1nnc(s1)S(=O)(=O)N"
CELECOXIB = "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"


class _BlockDraw:
    """Makes rdkit.Chem.Draw unimportable, as the serverless runtime does."""

    def find_spec(self, name, path=None, target=None):
        if name == "rdkit.Chem.Draw" or name.startswith("rdkit.Chem.Draw."):
            raise ImportError(f"No module named {name!r} (no X11 in this runtime)")
        return None


@pytest.fixture
def without_x11():
    blocker = _BlockDraw()
    sys.meta_path.insert(0, blocker)
    removed = {name: module for name, module in sys.modules.items()
               if name.startswith("rdkit.Chem.Draw")}
    for name in removed:
        del sys.modules[name]
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(removed)


def test_draws_without_x11(without_x11):
    """The whole point: a drawing is produced with no X11 available."""
    depict.svg.cache_clear()
    markup = depict.svg(ACETAZOLAMIDE)
    assert markup is not None
    assert markup.lstrip().startswith("<svg")
    assert "<line" in markup


def test_does_not_import_rdkit_draw(without_x11):
    """Drawing must not pull in the X11-linked module, even indirectly."""
    depict.svg.cache_clear()
    depict.svg(CELECOXIB)
    assert not [name for name in sys.modules if name.startswith("rdkit.Chem.Draw")]


def test_is_inline_ready():
    """No XML prolog, which is invalid inside an HTML document."""
    markup = depict.svg(ACETAZOLAMIDE)
    assert not markup.lstrip().startswith("<?xml")


def test_skeleton_follows_the_page_colour():
    """Carbon bonds inherit the theme; heteroatoms keep element colours."""
    markup = depict.svg(ACETAZOLAMIDE)
    assert 'stroke="currentColor"' in markup
    assert depict.ELEMENT_COLOURS["N"] in markup
    assert depict.ELEMENT_COLOURS["S"] in markup


def test_labels_carry_hydrogens_and_skip_carbon():
    """A sulfonamide reads NH2; carbons stay bare, as in any drawn formula."""
    markup = depict.svg(ACETAZOLAMIDE)
    assert "NH2" in markup
    assert ">C<" not in markup


def test_unparsable_smiles_returns_none():
    assert depict.svg("XQZ!!") is None
    assert depict.svg("") is None


def test_respects_the_requested_size():
    markup = depict.svg(ACETAZOLAMIDE, width=200, height=120)
    assert 'viewBox="0 0 200 120"' in markup


@pytest.mark.parametrize("smiles", [
    ACETAZOLAMIDE,
    CELECOXIB,
    "CCOc1ccc2nc(S(N)(=O)=O)sc2c1",     # fused rings
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",       # caffeine
    "CC#N",                             # triple bond
    "C[N+](C)(C)CC([O-])=O",            # formal charges
    "O",                                # a single atom, no bonds
])
def test_draws_a_range_of_molecules(smiles):
    markup = depict.svg(smiles)
    assert markup is not None and markup.lstrip().startswith("<svg")
