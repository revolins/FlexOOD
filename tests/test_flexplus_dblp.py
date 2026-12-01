"""FLEX+ on few-shot DBLP: score-level equivalence with the original FLEX+ read (no labels, no metric).

    FLEX_REF=<reference tree> OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 pytest tests/test_flexplus_dblp.py [--slow]

Reference: $FLEX_REF/output/flexplus_port/dblp/, written from the original sealed per-seed arrays (shuffled 51-candidate
blocks), mapped to the release's test layout through each candidate's (author, paper) ids:
  ref_dblp.npz     per seed the FLEX test scores S, FLEX+ = S + gamma u w c, and c, w (release order)
  regen_dblp.npz   seed 1: validation fused scores and columns, the test band's columns, scores and query tops
  frozen fusion on the reference base                                 bit-identical
  reranker refit from the validation rows -> u, c, w, the term (seed 1)      bit-identical
  --slow  the release's own FLEX test scores (CPU, weights, no metric) vs S      |diff| <= 1e-4 (GPU float noise); FLEX+ likewise
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import reference as R  # noqa: E402
from flex_www.flex import flexplus as AFP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'review_data/dblp/flexplus_dblp.npz'
TOL_BASE = 1e-4      # CPU here vs the original GPU run: observed max |diff| 4.5e-6 .. 2.0e-5 over the 10 seeds
pytestmark = pytest.mark.skipif(not R.available(), reason="needs FLEX_REF")


def ref(name):
    return np.load(R.REF / 'output/flexplus_port/dblp' / name)


def test_frozen_fuse():
    d, Z = AFP.load_data(DATA), ref('ref_dblp.npz')
    for s in d.seeds:
        assert np.array_equal(d.fuse(s, Z[f's{s}_S']), Z[f's{s}_F'])


def test_regen_reranker():
    d, G = AFP.load_data(DATA), ref('regen_dblp.npz')
    u = AFP.dblp_u(G['Sn'])
    assert u == float(d.seed[1]['u'])
    m, ecdf = AFP.dblp_fit(G['Sp'], G['Sn'], G['Xp'], G['Xn'], u, 1)
    c, w = AFP.dblp_channel(m, ecdf, G['Xt_band'], G['St_band'], G['T_band'], u)
    assert np.array_equal(c, G['c_band']) and np.array_equal(w, G['w_band'])
    assert np.array_equal(float(d.seed[1]['gamma']) * u * w * c, d.seed[1]['term_band'])


@pytest.mark.slow
def test_release_base_scores():
    """The release's FLEX test scores from the shipped weights (CPU, no metric) are the base the read fused."""
    import torch
    from flex_www.flex.run import load_config
    R.data_root()
    cfg = load_config(REPO / 'configs/flex/dblp.yaml')
    S, pairs = AFP.flex_test_scores(cfg, REPO / 'review_weights/dblp/RSTAR_ISS', torch.device('cpu'))
    d, Z = AFP.load_data(DATA), ref('ref_dblp.npz')
    for s in d.seeds:
        d.check_pairs(s, pairs[s])
        assert np.abs(S[s] - Z[f's{s}_S']).max() <= TOL_BASE
        assert np.abs(d.fuse(s, S[s]) - Z[f's{s}_F']).max() <= TOL_BASE
