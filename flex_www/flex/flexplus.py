"""FLEX+ on the Amazon cross-domain cells (Photo_to_Computers, Computers_to_Photo) and on few-shot DBLP: the FLEX row
(RSTAR_ISS) plus a cutoff channel trained on validation pairs near the cutoff, deployed per seed. The DBLP form is at the
end of this docstring.

Amazon: the FLEX row at its Hits@50 selection state plus the cutoff channel of flex_www/collab/flexplus.py (each seed has
its own split).

    FLEX+_s = S_s + gamma_s * c_s(pair)            S_s = the FLEX fused score of seed s (fusion.fuse with the recorded g)

Deploy (per seed s; Amazon has no temporal edit, so validation and test use the same train graph)
  pool      40 blocks of uniform non-edges of the seed's train graph (no train edge, no validation pair), each block the
            size of the official validation negative set, scored by the same FLEX stack (validation mining)
  locator   t = pool score at rank K * 40, u = t - pool score at rank 4K * 40 (K = 50: the Hits@50 cutoff of one block)
            depth = (S - t) / u
  trees     depth-input HistGradientBoosting (the collab configuration, tree seeds 0-9), fit on ALL validation positives
            with depth in [-2, 2) against the pool non-edges with depth in [-2, 2), depth-bin balanced weights; columns =
            the 24 pair columns (17 FLEX pair features, 3 feature-similarity columns, act, rel, iss, log degree product)
  channel   c = u * Centre(pool band).chan(depth, rho): ramp(depth) (2 q - 1) in units of u, 0 below depth -2
  gamma     per seed: the median of its six validation fold picks (3 fold seeds x 2 halves; deployed net-repair rule at
            K = 20 / 50 against 10 fresh validation draws, grid 0 .. 2), Hits@50
Nothing is fitted or selected on test labels.

Shipped vs regenerable
  frozen data   review_data/amazon/flexplus_<cell>.npz (label-free): per seed gamma, t, u, the band columns of its test
                pairs (depth >= -2; c = 0 on every other test pair) with their pairs and c. `fuse()` adds gamma c to the
                release's own FLEX test scores (`flex_test_scores()`, or --flexplus in flex_www.flex.run weights mode).
  weights       review_weights/<cell>/RSTAR_ISS/seed<s>_{model,predictor}.pt: the FLEX encoder states (Hits@50 selection)
                the base scores and the cutoff channel were computed from.
  regenerable   `locate`, `fit_deploy_trees`, `deploy_channel` (reusing collab flexplus Centre / tree rule).
  not shipped   the validation mining (pool and draws scored by the FLEX stack, their 24 columns) and the validation fold
                picks: frozen here as t, u, gamma and c.

DBLP (few-shot, MRR; each test query = one author with its positive paper and 50 negative papers, 51 candidates)
    FLEX+_s = S_s + gamma u_s w c                 S_s = the FLEX fused score (g = [0, 0, 1], MRR selection state)
  u_s     median over validation queries of (top-1 minus top-5 negative fused score)
  model   HistGradientBoosting (300 iters, lr 0.05, 15 leaves, min_samples_leaf 20, l2 1.0, random_state = s) on the 24 pair
          columns only (17 pair features, 3 feature-similarity columns, act, rel, xc, iss), fit on ALL contested validation
          rows: each query's positive vs its negatives with S >= S_pos - u
  c       2 ECDF(model logit among the contested validation negatives) - 1
  w       clip((S - (T - 2u)) / u, 0, 1), T = the top fused score among the query's 51 candidates (label-free)
  gamma   2.0 (median of the author-grouped validation fold picks)
  frozen data   review_data/dblp/flexplus_dblp.npz: per seed gamma, u, and on the release's own test layout (test_pos then
                test_neg) the pairs with w > 0 and their term gamma u w c; the sha256 of that pair list. Regenerable:
                `dblp_u`, `dblp_fit`, `dblp_channel` (from the validation fused scores and columns, not shipped).
"""
from pathlib import Path

import numpy as np
import torch
import yaml

from ..collab import flexplus as CFP

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/amazon/flexplus.yaml').read_text())
CELLS = tuple(CONFIG['cells'])
K = CONFIG['K']
NPOOL = CONFIG['pool_blocks']
TREE_SEEDS = tuple(CONFIG['tree_seeds'])


# ---------------------------------------------------------------------------------------------------------- frozen data
class FlexPlusAmazon:
    """review_data/amazon/flexplus_<cell>.npz: per seed gamma, t, u, band_idx, band_pairs, c_band, n_pairs."""

    def __init__(self, path):
        Z = np.load(path)
        self.seeds = [int(s) for s in Z['seeds']]
        self.seed = {s: {k: Z[f's{s}_{k}'] for k in ('gamma', 't', 'u', 'band_idx', 'band_pairs', 'c_band', 'n_pairs')}
                     for s in self.seeds}

    def check_pairs(self, s, test_pairs):
        """test_pairs: the seed's test pairs in score order (positives then negatives, as the prediction list)."""
        d = self.seed[s]
        assert len(test_pairs) == int(d['n_pairs']) and np.array_equal(np.asarray(test_pairs)[d['band_idx']], d['band_pairs'])

    def fuse(self, s, S):
        """FLEX+ scores of seed s from its FLEX test scores S (float64 vector over the test pairs)."""
        d = self.seed[s]
        S = np.asarray(S, np.float64)
        assert S.shape == (int(d['n_pairs']),)
        out = S.copy()
        out[d['band_idx']] = S[d['band_idx']] + float(d['gamma']) * d['c_band']
        return out


class FlexPlusDBLP:
    """review_data/dblp/flexplus_dblp.npz: per seed gamma, u, band_idx, term_band (= gamma u w c) on the release's test
    layout (test_pos, then test_neg flattened), whose pair list has sha256 pairs_sha256."""

    def __init__(self, path):
        Z = np.load(path)
        self.seeds = [int(s) for s in Z['seeds']]
        self.n_pairs, self.pairs_sha256 = int(Z['n_pairs']), str(Z['pairs_sha256'])
        self.seed = {s: {k: Z[f's{s}_{k}'] for k in ('gamma', 'u', 'band_idx', 'term_band')} for s in self.seeds}

    def check_pairs(self, s, test_pairs):
        import hashlib
        p = np.ascontiguousarray(np.asarray(test_pairs, np.int64))
        assert len(p) == self.n_pairs and hashlib.sha256(p.tobytes()).hexdigest() == self.pairs_sha256, 'test pair layout differs'

    def fuse(self, s, S):
        d = self.seed[s]
        S = np.asarray(S, np.float64)
        assert S.shape == (self.n_pairs,)
        out = S.copy()
        out[d['band_idx']] = S[d['band_idx']] + d['term_band']
        return out


def load_data(path):
    """FLEX+ data file of an Amazon cell or of DBLP."""
    return FlexPlusDBLP(path) if 'pairs_sha256' in np.load(path).files else FlexPlusAmazon(path)


def fuse_preds(Q, d, s):
    """Apply FLEX+ to a fused prediction list Q (fusion.fuse output): test positives Q[3] and negatives Q[4]."""
    n3 = Q[3].numel()
    S = torch.cat([Q[3].reshape(-1), Q[4].reshape(-1)]).double().numpy()
    F = torch.from_numpy(d.fuse(s, S))
    Q = list(Q)
    Q[3], Q[4] = F[:n3].view(Q[3].shape), F[n3:].view(Q[4].shape)
    return Q


# ---------------------------------------------------------------------------------------------------------- regeneration
def locate(S_pool):
    """Label-free locator from the pool scores (all 40 blocks): (t, u)."""
    t = CFP.kth(S_pool, K * NPOOL)
    return t, max(t - CFP.kth(S_pool, 4 * K * NPOOL), 1e-9)


def fit_deploy_trees(Xv, Dv, Xpool, Dpool):
    """Deploy trees: validation positives (Xv, depth Dv) vs pool non-edges, both restricted to depth [-2, 2)."""
    mv, mp = (Dv >= -2) & (Dv < 2), (Dpool >= -2) & (Dpool < 2)
    X = np.r_[Xv[mv], Xpool[mp]].astype(np.float64)
    y = np.r_[np.ones(int(mv.sum())), np.zeros(int(mp.sum()))]
    return CFP.fit_trees(X, y, np.r_[Dv[mv], Dpool[mp]], seeds=TREE_SEEDS)


def deploy_channel(models, Xpool, Dpool, Xpt, Dpt, u):
    """c on the test pairs: u * Centre(pool rows with depth >= -2).chan(depth, rho); rows below -2 get 0."""
    pb, tb = Dpool >= -2, Dpt >= -2
    cen = CFP.Centre(Dpool[pb], CFP.tree_rho(models, np.asarray(Xpool[pb], np.float64), Dpool[pb]))
    r = np.zeros(len(Dpt))
    r[tb] = CFP.tree_rho(models, np.asarray(Xpt[tb], np.float64), Dpt[tb])
    return u * cen.chan(Dpt, r)


DBLP_HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)


def dblp_u(Sn):
    """u from the validation fused scores of the negatives Sn [queries, 50]."""
    srt = -np.sort(-Sn, 1)
    return float(np.median(srt[:, 0] - srt[:, 4]))


def dblp_fit(Sp, Sn, Xp, Xn, u, seed):
    """Reranker on the contested validation rows: Sp [Q], Sn [Q, 50], Xp [Q, F], Xn [Q, 50, F]. -> (model, sorted logits of
    the contested negatives = the ECDF reference)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cont = Sn >= (Sp - u)[:, None]
    Xpos = Xp[cont.any(1)]
    qn, jn = np.nonzero(cont)
    Xneg = Xn[qn, jn]
    m = HistGradientBoostingClassifier(random_state=seed, **DBLP_HGB).fit(np.r_[Xpos, Xneg], np.r_[np.ones(len(Xpos)), np.zeros(len(Xneg))])
    return m, np.sort(m.decision_function(Xneg))


def dblp_channel(model, ref, X, S, T, u):
    """(c, w) of test candidates: X their columns, S their fused scores, T the top fused score of each one's query."""
    c = 2 * np.searchsorted(ref, model.decision_function(X), 'right') / len(ref) - 1
    return c, np.clip((S - (T - 2 * u)) / u, 0, 1)


# ---------------------------------------------------------------------------------------------------------- base scores
def flex_test_scores(cfg, ckpt_dir, device, log=print):
    """The release's FLEX test scores per seed WITHOUT computing any metric: weights mode up to the fusion (load each
    seed's checkpoint, score its pairs, refit the channels, fuse with the recorded g). -> ({seed: S}, {seed: test pairs})."""
    from .run import checkpoint_paths, fit_channels
    from .fusion import fuse
    from ..evaluate import predict_heart, predict_pooled
    from ..train import prepare
    spec = cfg.spec
    graphs, edges, P, pairs = {}, {}, {}, {}
    bs = None
    seeds = spec.seeds()
    for run_idx, s in enumerate(seeds):
        ctx = prepare(spec, s, run_idx, device, None, bs, warm_start=False)
        bs = ctx.batch_sizes
        mpath, ppath = checkpoint_paths(cfg, ckpt_dir, s, run_idx, ctx.split.dataset)
        for mod, p in ((ctx.model, mpath), (ctx.predictor, ppath)):
            mod.load_state_dict(torch.load(p, map_location=ctx.graph.data.x.device))
        with torch.no_grad():
            if ctx.split.layout == 'heart':
                P[s] = predict_heart(ctx.model, ctx.predictor, ctx.graph, ctx.edges, *ctx.batch_sizes)
            else:
                P[s] = predict_pooled(ctx.model, ctx.predictor, ctx.graph, ctx.edges, ctx.batch_sizes[0], spec.use_valedges_as_input)
        graphs[s], edges[s] = ctx.graph, [t.detach().cpu() for t in ctx.edges]
        pairs[s] = np.vstack([edges[s][3].numpy().reshape(-1, 2), edges[s][4].numpy().reshape(-1, 2)])
        log(f'seed {s}: scored')
    _, _, _, chans, _ = fit_channels(cfg, seeds, graphs, edges, log)
    g = tuple(cfg.expected['g'])
    out = {}
    for s in seeds:
        Q = fuse(P[s], chans[s], s, g)
        out[s] = torch.cat([Q[3].reshape(-1), Q[4].reshape(-1)]).double().numpy()
    return out, pairs
