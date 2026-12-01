"""FLEX+ on real ogbl-collab: the released cutoff channel reproduces the original FLEX+ scores (score level, no labels).

    FLEX_REF=<reference tree> OMP_NUM_THREADS=9 MKL_NUM_THREADS=9 pytest tests/test_flexplus.py [--gpu]

Reference: $FLEX_REF/output/flexplus_port/flexplus_ref.npz, written by the original pipeline from its sealed test-time
arrays with the code that fused the read (base row ISS10+AD+CN_REC2 per run, each arm's channel and the fused scores for
the 'draws' and 'adopted' gamma, on the band columns), and twin_fixture.npz (cached twin subgraph items + reference rho).
Every comparison is between score arrays; no label is read and no metric is computed.
  frozen channels / fusion    bit-identical (observed max |diff| 0)
  depth from the base          bit-identical
  twin port (CPU vs the original GPU scores)   subgraphs identical; rho within 1e-5 (observed <= 1e-6)
  --gpu: the release's own FLEX base scores (weights mode) and FLEX+ scores vs the reference, |diff| <= 1e-9
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import reference as R  # noqa: E402
from flex_www.collab import flexplus as FP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'review_data/ogbl-collab/flexplus.npz'
pytestmark = pytest.mark.skipif(not R.available(), reason="needs FLEX_REF")


def ref(name='flexplus_ref.npz'):
    return np.load(R.REF / 'output/flexplus_port' / name)


@pytest.fixture(scope='module')
def frozen():
    d = FP.FlexPlusData(DATA)
    return d, FP.channels(d), ref()


def test_layout(frozen):
    d, _, Z = frozen
    assert [str(a) for a in Z['arms']] == d.arms == list(FP.ARMS)
    assert np.array_equal(Z['band_idx'], d.band_idx)
    assert d.D_band.shape == (len(d.u), len(d.band_idx)) and Z['Sb'].shape == (len(d.u), d.n_pairs)


@pytest.mark.parametrize('arm', FP.ARMS)
def test_channels(frozen, arm):
    d, ch, Z = frozen
    assert np.array_equal(ch[arm], Z[f'chan|{arm}'])


@pytest.mark.parametrize('gamma', ['draws', 'adopted'])
@pytest.mark.parametrize('arm', FP.ARMS)
def test_fused(frozen, arm, gamma):
    d, ch, Z = frozen
    Sb = Z['Sb']
    out = np.stack(FP.fuse(list(Sb), d, arm, gamma, ch))
    assert np.array_equal(out[:, d.band_idx], Z[f'fused|{arm}|{gamma}'])
    off = np.setdiff1d(np.arange(d.n_pairs), d.band_idx)
    assert np.array_equal(out[:, off], Sb[:, off])


def test_depth_from_base(frozen):
    """The frozen depth is the depth of the base scores: channels(d, depth(S_band)) gives the same channel."""
    d, ch, Z = frozen
    Db = FP.depth(Z['Sb'][:, d.band_idx], d.t, d.u)
    assert np.array_equal(Db, d.D_band)
    assert np.array_equal(FP.channels(d, Db)[FP.PRIMARY], ch[FP.PRIMARY])


def test_twin_port():
    """Subgraph extraction on the test-time history graph reproduces the cached items; the ported CutoffDenoiser with the
    released weights reproduces each twin seed's rho (original: GPU, here: CPU float32)."""
    from flex_www.collab import cutoff_twin as CT
    from flex_www.collab.data import load_collab
    c = load_collab(R.data_root())
    g = CT.History(c, 'test')
    X = ref('twin_fixture.npz')
    no, eo = X['node_off'], X['edge_off']
    cached = [(X['nodes'][no[i]:no[i + 1]], X['edges'][eo[i]:eo[i + 1]], X['hu'][no[i]:no[i + 1]], X['hv'][no[i]:no[i + 1]])
              for i in range(len(X['pairs']))]
    for (u, v), cs in zip(X['pairs'], cached):
        assert all(np.array_equal(a, b) for a, b in zip(CT.subgraph(g.A, u, v), cs))
    for i, s in enumerate(X['twin_seeds']):
        m, mu, sd = CT.load_twin(REPO / f'review_weights/ogbl-collab/cutoff_twin/seed{s}.pt')
        assert np.abs(CT.score(m, g, cached, X['F52'], mu, sd) - X['rho'][i]).max() <= 1e-5


@pytest.mark.gpu
def test_flexplus_scores_from_weights():
    """End to end: the release's FLEX scores (weights mode) are the reference base, and FLEX+ on them the reference FLEX+."""
    import torch
    from flex_www.collab.data import load_collab
    from flex_www.collab.run import flex
    c = load_collab(R.data_root())
    Z = ref()
    res = flex(c, REPO / 'review_weights/ogbl-collab', REPO / 'review_data/ogbl-collab', torch.device('cuda:0'),
               flexplus=DATA, keep_scores=True)
    base = np.stack(res['scores'][FP.BASE_ROW])
    assert np.abs(base - Z['Sb']).max() <= 1e-9
    d = FP.FlexPlusData(DATA)
    for row, arm in (('FLEX+', FP.PRIMARY), ('FLEX+|twin', 'twin'), ('FLEX+|trees_depth_input', 'trees_depth_input')):
        S = np.stack(res['scores'][row])
        assert np.abs(S[:, d.band_idx] - Z[f'fused|{arm}|draws']).max() <= 1e-9
