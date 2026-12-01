"""FLEX+ on the Amazon cross-domain cells: score-level equivalence with the original FLEX+ read (no labels, no metric).

    FLEX_REF=<reference tree> OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 pytest tests/test_flexplus_amazon.py [--slow]

Reference: $FLEX_REF/output/flexplus_port/amazon/, written from the original sealed per-seed arrays:
  ref_<cell>.npz     per seed the FLEX test scores S_pt the read used, FLEX+ = S_pt + gamma c, the test pairs
  regen_<cell>.npz   per seed the deploy-tree inputs (validation positives and pool rows with their depth, test band rows) and c
  frozen fusion on the reference base          bit-identical (observed max |diff| 0)
  deploy trees refit from the regen inputs -> c (all seeds)                        bit-identical
  --slow  the release's own FLEX test scores (CPU, weights, no metric) vs S_pt       |diff| <= TOL_BASE; FLEX+ likewise
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import reference as R  # noqa: E402
from flex_www.flex import flexplus as AFP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TOL_BASE = 1e-9
pytestmark = pytest.mark.skipif(not R.available(), reason="needs FLEX_REF")


def ref(name):
    return np.load(R.REF / 'output/flexplus_port/amazon' / name)


def data(cell):
    return AFP.FlexPlusAmazon(REPO / AFP.CONFIG['cells'][cell]['data'])


@pytest.mark.parametrize('cell', AFP.CELLS)
def test_frozen_fuse(cell):
    d, Z = data(cell), ref(f'ref_{cell}.npz')
    for s in d.seeds:
        d.check_pairs(s, Z[f's{s}_PT'])
        assert np.array_equal(d.fuse(s, Z[f's{s}_S_pt']), Z[f's{s}_F_pt'])


@pytest.mark.parametrize('cell', AFP.CELLS)
def test_regen_channel(cell):
    """Deploy trees refit from the validation mining's band rows reproduce c, every seed (a few seconds per seed)."""
    Z, d = ref(f'regen_{cell}.npz'), data(cell)
    for s in d.seeds:
        g = lambda k: Z[f's{s}_{k}']  # noqa: E731
        models = AFP.fit_deploy_trees(g('Xv'), g('Dv'), g('Xpool'), g('Dpool'))
        c = AFP.deploy_channel(models, g('Xpool'), g('Dpool'), g('Xpt'), g('Dpt'), float(d.seed[s]['u']))
        assert np.array_equal(c, d.seed[s]['c_band'])


@pytest.mark.slow
@pytest.mark.parametrize('cell', AFP.CELLS)
def test_release_base_scores(cell):
    """The release's FLEX test scores from the shipped weights (CPU, no metric) are the base the read fused, and FLEX+ on
    them is the read's FLEX+ (about 1 h per cell on CPU)."""
    import torch
    from flex_www.flex.run import load_config
    R.data_root()
    cfg = load_config(REPO / f'configs/flex/{cell}.yaml')
    S, pairs = AFP.flex_test_scores(cfg, REPO / AFP.CONFIG['cells'][cell]['weights'], torch.device('cpu'))
    d, Z = data(cell), ref(f'ref_{cell}.npz')
    for s in d.seeds:
        assert np.array_equal(pairs[s], Z[f's{s}_PT'])
        assert np.abs(S[s] - Z[f's{s}_S_pt']).max() <= TOL_BASE
        assert np.abs(d.fuse(s, S[s]) - Z[f's{s}_F_pt']).max() <= TOL_BASE
