"""FLEX+ on real ogbl-collab: the FLEX row (R* + age10 + ISS10 + AD + CN_REC2, test Hits@50 71.74) plus a CUTOFF CHANNEL.

Why        the FLEX stack is held at its Hits@K cutoff by a few dozen stable negatives. A discriminator trained on pairs
           NEAR that cutoff (validation links vs mined non-edges that score like them) re-orders only the band around the
           cutoff and leaves every other score unchanged.
Fusion     per run r (10 GCN seeds x 3 twin seeds = 30 runs), on the FLEX score S_r of every test pair:
               FLEX+_r = S_r + gamma_r * u_r * c_r(pair)
Locator    label-free, from a pool of N uniform non-edges of the test-time graph scored by the same FLEX stack:
               t_r = score at rank K_eff(50), u_r = t_r - score at rank K_eff(200)   (K_eff = K * N / 100,000)
               depth_r(pair) = (S_r - t_r) / u_r          (depth 0 = the Hits@50 cutoff, unit = the 50 -> 200 gap)
Channel    c_r = ramp(depth) * (2 q - 1) on the band depth >= -2 (0 below): ramp rises 0 -> 1 over depth [-2, -1];
           q = ECDF of the residual rho - m(depth) over the pool's band entries, m(depth) = median rho of pool entries in
           that depth bin (Centre). c is bounded in [-1, 1] and 0 for a typical pool non-edge.
rho (arm)  twin                      mean logit of the 10 validation-trained cutoff twins (cutoff_twin.py)
           trees_depth_input         mean decision value of 10 boosted-tree models (seeds 10-19) over the 52 x-free pair
                                     columns + the run-mean depth
           twin+trees_depth_input    the sum of the two, each robust-z-scored on the pool (median / 1.4826 MAD)  [FLEX+]
gamma      per run and arm on VALIDATION: the deployed net-repair criterion (fuse.pick's rule: mean over K in {20, 50} of
           positives entering minus leaving the top K; ties -> smaller |gamma|; gamma kept only if Hits@50 strictly
           improves) over the non-negative band-relative grid REL, evaluated on all validation half-B positives against 10
           fresh validation-year draws of 100k non-edges (draw_pick). 'adopted' = the earlier pick on half B's official
           negatives (descriptive only).
Nothing is fitted or selected on test labels: the pool, locator, depth and channels are label-free; models and gamma
are fit on validation / mirror data.

Shipped vs regenerable
  frozen data   review_data/ogbl-collab/flexplus.npz (label-free): per run t, u, gamma (draws, adopted); for the band
                columns of the test pairs (pairs with depth >= -2 in any run; c = 0 elsewhere) the depth and each arm's
                raw rho (trees; the 10 twin seeds); for the 68,745 pool band survivors (of a 2M-pair pool) their depth
                and rho. `channels()` rebuilds every arm's c from these exactly as the original run did.
  weights       review_weights/ogbl-collab/cutoff_twin/seed<s>.pt: the 10 validation-trained cutoff twins.
  regenerable   the twin model, its subgraph inputs and scoring (cutoff_twin.py), the locator, depth, ramp, Centre,
                robust z, the tree training rule (fit_trees) and the gamma pick (draw_pick) below.
  not shipped   the 2M-pair test-time pool scored by the full FLEX stack, the 52 x-free pair columns, the validation
                mining that builds the tree / twin training sets and the validation draws: heavy (GPU hours, about
                5 GB of intermediate arrays) and frozen here as their outputs.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parents[2] / 'configs/collab/flexplus.yaml'
BASE_ROW = 'ISS10+AD+CN_REC2'


@lru_cache(maxsize=1)
def _c():
    """configs/collab/flexplus.yaml: band, ramp, locator ranks, gamma grid, tree configuration."""
    return yaml.safe_load(CONFIG.read_text())


ARMS = ('twin', 'trees_depth_input', 'twin+trees_depth_input')
PRIMARY = 'twin+trees_depth_input'


# ---------------------------------------------------------------------------------------------------------- locator
def keff(K, nneg):
    return max(1, int(round(K * nneg / 100000)))


def kth(x, k):
    return np.partition(x, -k)[-k]


def locate(S_pool):
    """Label-free locator from pool non-edge scores S_pool [runs, npool] -> (t [runs], u [runs])."""
    k1, k4 = keff(_c()['locator']['k_loc'], S_pool.shape[1]), keff(_c()['locator']['k_unit'], S_pool.shape[1])
    t = np.array([kth(s, k1) for s in S_pool])
    return t, t - np.array([kth(s, k4) for s in S_pool])


def depth(S, t, u):
    """Per-run depth of the scores S [runs, m]; float32 as stored by the original run."""
    return ((S - t[:, None]) / u[:, None]).astype(np.float32)


def ramp(d):
    w, r = _c()['band'], _c()['ramp']
    return np.clip((d + w) / r, 0.0, 1.0)


def robust_z(x, ref):
    m = np.median(ref)
    return (x - m) / (1.4826 * np.median(np.abs(ref - m)) + 1e-9)


class Centre:
    """m(depth) and the residual ECDF from the pool's band entries (label-free): c = ramp(depth) * (2 q - 1)."""

    def __init__(self, D, r):
        band = _c()['band']
        d = D.ravel()
        x = np.broadcast_to(r, D.shape).ravel() if r.ndim == 1 else r.ravel()
        ok = d >= -band
        d, x = d[ok], x[ok]
        edges = np.r_[np.arange(-band, 0, 0.125), np.arange(0, 3.01, 0.25)]
        cs, ms = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (d >= lo) & (d < hi)
            if m.sum() >= 50:
                cs.append(d[m].mean())
                ms.append(np.median(x[m]))
        self.c, self.m = np.array(cs), np.array(ms)
        self.ref = np.sort(x - np.interp(d, self.c, self.m))

    def chan(self, D, r):
        """D [runs, m] per-run depth, r [m] -> c [runs, m]."""
        res = np.broadcast_to(r, D.shape) - np.interp(D, self.c, self.m)
        n = len(self.ref)
        q = (np.searchsorted(self.ref, res, 'left') + np.searchsorted(self.ref, res, 'right')) / (2.0 * n)
        return np.where(D >= -_c()['band'], ramp(D) * (2 * q - 1), 0.0)


# ---------------------------------------------------------------------------------------------------------- frozen data
class FlexPlusData:
    """review_data/ogbl-collab/flexplus.npz: everything FLEX+ adds to the FLEX scores, label-free."""

    def __init__(self, path):
        Z = np.load(path)
        self.arms = [str(a) for a in Z['arms']]
        self.gamma = {'draws': dict(zip(self.arms, Z['gamma_draws'])), 'adopted': dict(zip(self.arms, Z['gamma_adopted']))}
        self.gcn_seed, self.twin_seed = Z['gcn_seed'], Z['twin_seed']
        self.t, self.u = Z['t'], Z['u']
        self.band_idx, self.band_pairs, self.n_pairs = Z['band_idx'], Z['band_pairs'], int(Z['n_pairs'])
        self.D_band, self.D_pool = Z['D_band'], Z['D_pool']
        self.trees_band, self.trees_pool = Z['trees_band'], Z['trees_pool']
        self.twin_band, self.twin_pool = Z['twin_band'], Z['twin_pool']

    def check_layout(self, c, runs=None):
        """The band columns index the release's test pairs (c.PT), and the run order matches the FLEX picks."""
        assert len(c.PT) == self.n_pairs and np.array_equal(c.PT[self.band_idx], self.band_pairs), 'test pair layout differs'
        if runs is not None:
            assert [(r['gcn_seed'], r['twin_seed']) for r in runs] == list(zip(self.gcn_seed.tolist(), self.twin_seed.tolist()))


def arm_rhos(d):
    """{arm: (rho on the band columns, rho on the pool)} as the original run built them."""
    R = np.concatenate([d.twin_band, d.twin_pool], 1)                                         # [10 seeds, band + pool]
    tw = np.mean([R[i].astype(np.float64) for i in range(len(R))], 0)                         # mean over the 10 twin seeds
    nb = len(d.band_idx)
    tw_b, tw_p = tw[:nb], tw[nb:]
    tr_b, tr_p = d.trees_band, d.trees_pool
    return {'twin': (tw_b, tw_p),
            'trees_depth_input': (tr_b, tr_p),
            'twin+trees_depth_input': (robust_z(tr_b, tr_p) + robust_z(tw_b, tw_p), robust_z(tr_p, tr_p) + robust_z(tw_p, tw_p))}


def channels(d, D_band=None):
    """{arm: c [runs, n_band]} on the band columns (c = 0 on every other test pair). D_band defaults to the frozen depth;
    pass depth(S_band, d.t, d.u) to use the depth of your own FLEX scores instead (identical when they are identical)."""
    D = (d.D_band if D_band is None else D_band).astype(np.float64)
    Dp = d.D_pool.astype(np.float64)
    out = {}
    for arm, (rb, rp) in arm_rhos(d).items():
        out[arm] = Centre(Dp, rp).chan(D, rb)
    return out


def fuse(base_rows, d, arm=PRIMARY, gamma='draws', ch=None):
    """FLEX+ scores: base_rows = the 30 per-run FLEX score vectors over c.PT (row ISS10+AD+CN_REC2, run order of the picks).
    Returns a list of 30 float64 vectors: S + gamma u c on the band columns, S unchanged elsewhere."""
    ch = channels(d) if ch is None else ch
    S = np.stack([np.asarray(s, np.float64) for s in base_rows])
    assert S.shape == (len(d.u), d.n_pairs)
    w = np.asarray(d.gamma[gamma][arm]) * d.u
    out = S.copy()
    out[:, d.band_idx] = S[:, d.band_idx] + w[:, None] * ch[arm]
    return list(out)


def rows(base_rows, d, gamma='draws'):
    """{row name: [30 vectors]} for the release table: FLEX+ (primary arm) and its two single-model arms."""
    ch = channels(d)
    return {'FLEX+': fuse(base_rows, d, PRIMARY, gamma, ch),
            'FLEX+|twin': fuse(base_rows, d, 'twin', gamma, ch),
            'FLEX+|trees_depth_input': fuse(base_rows, d, 'trees_depth_input', gamma, ch)}


# ---------------------------------------------------------------------------------------------------------- regeneration
EDGES = np.arange(-2, 2.01, 0.25)


def tree_weights(y, dep, emph='flat'):
    """Depth-bin balanced sample weights: inside every 0.25-depth bin of [-2, 2) positives and negatives get equal total
    weight ('top' would up-weight bins near / above the cutoff; FLEX+ uses 'flat'); bins with one class get 0."""
    b = np.clip(np.searchsorted(EDGES, dep, side='right') - 1, 0, len(EDGES) - 2)
    w = np.zeros(len(y))
    lo = EDGES[:-1]
    e = np.where(lo < -1, 1.0, np.where(lo < 0, 2.0, 4.0)) if emph == 'top' else np.ones(len(lo))
    for j in range(len(lo)):
        for cl in (0, 1):
            m = (b == j) & (y == cl)
            if m.any() and ((b == j) & (y == 1 - cl)).any():
                w[m] = e[j] / m.sum()
    return w * len(y) / w.sum()


def fit_trees(F52, y, dep, seeds=None):
    """The trees_depth_input arm: HistGradientBoosting on [52 columns, run-mean depth], one model per seed.
    Training rows (validation world): validation half-B positives with run-mean depth in [-2, 2) against the pool locator,
    and mined pool non-edges with run-mean depth in [-2, 2). seeds: tree seeds (default: the collab ones, 10-19)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cfg = _c()['trees']
    w = tree_weights(y, dep, cfg['emph'])
    X = np.c_[F52, dep]
    keep = w > 0
    return [HistGradientBoostingClassifier(max_iter=cfg['iters'], learning_rate=cfg['learning_rate'], max_leaf_nodes=cfg['max_leaf_nodes'],
                                           min_samples_leaf=cfg['min_samples_leaf'], l2_regularization=cfg['l2_regularization'],
                                           random_state=s).fit(X[keep], y[keep], sample_weight=w[keep])
            for s in (cfg['seeds'] if seeds is None else seeds)]


def tree_rho(models, F52, dep):
    """rho = mean decision value over the tree seeds; dep = the run-mean depth of each pair."""
    X = np.c_[F52, dep]
    return np.mean([m.decision_function(X) for m in models], 0)


def draw_pick(Sp, blocks, r, grid=None):
    """gamma of run r on validation draws. Sp [runs, npos]: FLEX scores of the validation positives; blocks: per fresh draw
    (Sn [runs, nneg] scores of its non-edges, cn [runs, nneg] = u * c of its non-edges, cp [runs, npos] = u * c of the
    positives, {K: k}) with k = K for a 100k draw. Net repairs averaged over K in {20, 50} and over draws; ties -> smaller
    |gamma|; gamma kept only if the draw-mean Hits@50 strictly improves."""
    grid = tuple(_c()['gamma_grid']) if grid is None else grid
    Ks = (20, 50)
    pre = [(Sn[r], cn[r], cp[r], ks, {K: Sp[r] > kth(Sn[r], ks[K]) for K in Ks}) for Sn, cn, cp, ks in blocks]

    def crit(g):
        c, h = [], []
        for Sn, cn, cp, ks, base in pre:
            nk, ps, cc = Sn + g * cn, Sp[r] + g * cp, []
            for K in Ks:
                h1 = ps > kth(nk, ks[K])
                cc.append((h1 & ~base[K]).sum() - (base[K] & ~h1).sum())
                if K == 50:
                    h.append(h1.mean())
            c.append(np.mean(cc))
        return float(np.mean(c)), float(np.mean(h))
    h0 = float(np.mean([p[4][50].mean() for p in pre]))
    best = None
    for g in grid:
        key = (crit(g)[0], -abs(g), -g)
        if best is None or key > best[0]:
            best = (key, g)
    g = float(best[1])
    return 0.0 if g != 0 and not (crit(g)[1] > h0) else g
