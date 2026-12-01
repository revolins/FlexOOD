"""The cutoff twin of FLEX+: a DiGress graph transformer retrained as a discriminator for pairs near the Hits@K cutoff.

Model (CutoffDenoiser)   DiGress GraphTransformer (4 layers, dx 128, de 32, dy 64, 8 heads), x-free (no node features of
                         the dataset: they encode <= 2017 co-authorship and leak on lag mirrors)
    node input   hop one-hots to each endpoint (4 + 4), anchor flag (2), log degree, log recent degree (last 2 years) and
                 author age on the world's history graph (3)                                                 13 dims
    edge input   adjacency one-hot (2; the target pair's own entry always masked), recency (Y - last year) / 10 and
                 log1p(summed weight) of the history edge (2)                                                  4 dims
    global token the 52 x-free pair columns (float32-rounded), robust-standardised with the training set's median / IQR,
                 clipped to +-5                                                                                52 dims
    output       rho = anchor-edge logit (class 1 minus class 0, symmetrised)
Subgraphs   2-hop enclosing subgraph of the pair on the world's history graph: <= 30 sampled neighbours per node per hop
            (numpy default_rng seeded by the pair), <= 150 nodes (closest hops kept), the pair's own edge removed.
Weights     10 seeds trained on the VALIDATION world (history <= 2017, positives = validation links near the cutoff,
            negatives = mined non-edges near the cutoff), AdamW 2e-4, batch 64, 3000 steps, checkpoint by held-out weighted
            CE. Shipped: review_weights/ogbl-collab/cutoff_twin/seed<s>.pt = {state, mu, sd, steps, best_held}.
Deployment  one year forward: the validation-trained twins score pairs on the TEST-time history graph (train rows + the
            2018 validation edges; world 'test', Y = 2018). rho of the FLEX+ twin arm = mean over the 10 seeds.

GraphTransformer / XEyTransformerLayer / NodeEdgeBlock / Xtoy / Etoy are ported from DiGress (MIT,
third_party/DiGress_LICENSE); module names are kept so the released state dicts load strictly.
"""
import math

import numpy as np
import scipy.sparse as ss
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import N

K_PER_HOP, MAX_NODES = 30, 150
SEEDS = tuple(range(1, 11))


# ---------------------------------------------------------------------------------------------------------- DiGress port
def _mask(X, E, y, node_mask):
    x_mask = node_mask.unsqueeze(-1)
    return X * x_mask, E * x_mask.unsqueeze(2) * x_mask.unsqueeze(1), y


class Xtoy(nn.Module):
    def __init__(self, dx, dy):
        super().__init__()
        self.lin = nn.Linear(4 * dx, dy)

    def forward(self, X):
        return self.lin(torch.hstack((X.mean(dim=1), X.min(dim=1)[0], X.max(dim=1)[0], X.std(dim=1))))


class Etoy(nn.Module):
    def __init__(self, d, dy):
        super().__init__()
        self.lin = nn.Linear(4 * d, dy)

    def forward(self, E):
        z = torch.hstack((E.mean(dim=(1, 2)), E.min(dim=2)[0].min(dim=1)[0], E.max(dim=2)[0].max(dim=1)[0], torch.std(E, dim=(1, 2))))
        return self.lin(z)


class NodeEdgeBlock(nn.Module):
    """Self-attention over nodes with edge-conditioned scores (FiLM E -> X, y -> E, y -> X); also updates E and y."""

    def __init__(self, dx, de, dy, n_head):
        super().__init__()
        self.dx, self.de, self.dy, self.n_head, self.df = dx, de, dy, n_head, dx // n_head
        self.q, self.k, self.v = nn.Linear(dx, dx), nn.Linear(dx, dx), nn.Linear(dx, dx)
        self.e_add, self.e_mul = nn.Linear(de, dx), nn.Linear(de, dx)
        self.y_e_mul, self.y_e_add = nn.Linear(dy, dx), nn.Linear(dy, dx)
        self.y_x_mul, self.y_x_add = nn.Linear(dy, dx), nn.Linear(dy, dx)
        self.y_y = nn.Linear(dy, dy)
        self.x_y, self.e_y = Xtoy(dx, dy), Etoy(de, dy)
        self.x_out, self.e_out = nn.Linear(dx, dx), nn.Linear(dx, de)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

    def forward(self, X, E, y, node_mask):
        x_mask = node_mask.unsqueeze(-1)
        e1, e2 = x_mask.unsqueeze(2), x_mask.unsqueeze(1)
        bs, n = X.size(0), X.size(1)
        Q = (self.q(X) * x_mask).reshape(bs, n, self.n_head, self.df).unsqueeze(2)
        K = (self.k(X) * x_mask).reshape(bs, n, self.n_head, self.df).unsqueeze(1)
        Y = Q * K
        Y = Y / math.sqrt(Y.size(-1))
        E1 = (self.e_mul(E) * e1 * e2).reshape(bs, n, n, self.n_head, self.df)
        E2 = (self.e_add(E) * e1 * e2).reshape(bs, n, n, self.n_head, self.df)
        Y = Y * (E1 + 1) + E2
        newE = Y.flatten(start_dim=3)
        newE = self.y_e_add(y).unsqueeze(1).unsqueeze(1) + (self.y_e_mul(y).unsqueeze(1).unsqueeze(1) + 1) * newE
        newE = self.e_out(newE) * e1 * e2
        attn = F.softmax(Y, dim=2)
        V = (self.v(X) * x_mask).reshape(bs, n, self.n_head, self.df).unsqueeze(1)
        wV = (attn * V).sum(dim=2).flatten(start_dim=2)
        newX = self.y_x_add(y).unsqueeze(1) + (self.y_x_mul(y).unsqueeze(1) + 1) * wV
        newX = self.x_out(newX) * x_mask
        new_y = self.y_out(self.y_y(y) + self.x_y(X) + self.e_y(E))
        return newX, newE, new_y


class XEyTransformerLayer(nn.Module):
    def __init__(self, dx, de, dy, n_head, dim_ffX, dim_ffE, dim_ffy, dropout=0.1, eps=1e-5):
        super().__init__()
        self.self_attn = NodeEdgeBlock(dx, de, dy, n_head)
        self.linX1, self.linX2 = nn.Linear(dx, dim_ffX), nn.Linear(dim_ffX, dx)
        self.normX1, self.normX2 = nn.LayerNorm(dx, eps=eps), nn.LayerNorm(dx, eps=eps)
        self.dropoutX1, self.dropoutX2, self.dropoutX3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.linE1, self.linE2 = nn.Linear(de, dim_ffE), nn.Linear(dim_ffE, de)
        self.normE1, self.normE2 = nn.LayerNorm(de, eps=eps), nn.LayerNorm(de, eps=eps)
        self.dropoutE1, self.dropoutE2, self.dropoutE3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.lin_y1, self.lin_y2 = nn.Linear(dy, dim_ffy), nn.Linear(dim_ffy, dy)
        self.norm_y1, self.norm_y2 = nn.LayerNorm(dy, eps=eps), nn.LayerNorm(dy, eps=eps)
        self.dropout_y1, self.dropout_y2, self.dropout_y3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, X, E, y, node_mask):
        nX, nE, ny = self.self_attn(X, E, y, node_mask)
        X = self.normX1(X + self.dropoutX1(nX))
        E = self.normE1(E + self.dropoutE1(nE))
        y = self.norm_y1(y + self.dropout_y1(ny))
        X = self.normX2(X + self.dropoutX3(self.linX2(self.dropoutX2(F.relu(self.linX1(X))))))
        E = self.normE2(E + self.dropoutE3(self.linE2(self.dropoutE2(F.relu(self.linE1(E))))))
        y = self.norm_y2(y + self.dropout_y3(self.lin_y2(self.dropout_y2(F.relu(self.lin_y1(y))))))
        return X, E, y


class GraphTransformer(nn.Module):
    """DiGress GraphTransformer with only an edge output head (output dims X = 0, y = 0)."""

    def __init__(self, n_layers, input_dims, hidden_mlp_dims, hidden_dims, out_E):
        super().__init__()
        h = hidden_dims
        self.out_dim_E = out_E
        self.mlp_in_X = nn.Sequential(nn.Linear(input_dims['X'], hidden_mlp_dims['X']), nn.ReLU(), nn.Linear(hidden_mlp_dims['X'], h['dx']), nn.ReLU())
        self.mlp_in_E = nn.Sequential(nn.Linear(input_dims['E'], hidden_mlp_dims['E']), nn.ReLU(), nn.Linear(hidden_mlp_dims['E'], h['de']), nn.ReLU())
        self.mlp_in_y = nn.Sequential(nn.Linear(input_dims['y'], hidden_mlp_dims['y']), nn.ReLU(), nn.Linear(hidden_mlp_dims['y'], h['dy']), nn.ReLU())
        self.tf_layers = nn.ModuleList([XEyTransformerLayer(h['dx'], h['de'], h['dy'], h['n_head'], h['dim_ffX'], h['dim_ffE'], h['dim_ffy'],
                                                            h.get('dropout', 0.1)) for _ in range(n_layers)])
        self.mlp_out_E = nn.Sequential(nn.Linear(h['de'], hidden_mlp_dims['E']), nn.ReLU(), nn.Linear(hidden_mlp_dims['E'], out_E))

    def forward(self, X, E, y, node_mask):
        bs, n = X.shape[0], X.shape[1]
        diag = (~torch.eye(n).type_as(E).bool()).unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)
        E_to_out = E[..., :self.out_dim_E]
        new_E = self.mlp_in_E(E)
        new_E = (new_E + new_E.transpose(1, 2)) / 2
        nm = node_mask.float()
        X, E, y = _mask(self.mlp_in_X(X), new_E, self.mlp_in_y(y), nm)
        for layer in self.tf_layers:
            X, E, y = layer(X, E, y, nm)
        E = (self.mlp_out_E(E) + E_to_out) * diag
        E = 0.5 * (E + torch.transpose(E, 1, 2))
        return E * nm.unsqueeze(-1).unsqueeze(2) * nm.unsqueeze(-1).unsqueeze(1)


class CutoffDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.tf = GraphTransformer(4, {'X': 13, 'E': 4, 'y': 52}, {'X': 128, 'E': 32, 'y': 64},
                                   {'dx': 128, 'de': 32, 'dy': 64, 'n_head': 8, 'dim_ffX': 128, 'dim_ffE': 64, 'dim_ffy': 64,
                                    'dropout': 0.1}, out_E=2)

    def forward(self, X, E, y, M):
        lg = self.tf(X, E, y, M)
        lg = 0.5 * (lg[:, 0, 1] + lg[:, 1, 0])
        return lg[:, 1] - lg[:, 0]


def load_twin(path, device='cpu'):
    """-> (model in eval mode, mu, sd) from a released checkpoint."""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    m = CutoffDenoiser()
    m.load_state_dict(ck['state'])
    return m.to(device).eval(), ck['mu'].numpy(), ck['sd'].numpy()


# ---------------------------------------------------------------------------------------------------------- history graph
class History:
    """History graph of a world: per canonical pair the last year and the summed weight; per node log degree, log recent
    degree (pairs seen in the last two years) and age. world 'test': train rows + the 2018 validation edges, Y = 2018;
    world 'val': train rows (<= 2017), Y = 2017."""

    def __init__(self, c, world='test'):
        E, yr, Wt = c.E, c.Y, np.asarray(c.W, np.float64)
        Y = 2018 if world == 'test' else 2017
        m = yr <= Y
        E, yr, Wt = E[m], yr[m], Wt[m]
        if world == 'test':
            E = np.vstack([E, c.Ev])
            yr = np.r_[yr, np.full(len(c.Ev), 2018, yr.dtype)]
            Wt = np.r_[Wt, np.asarray(c.valid_weight, np.float64)]
        a, b = np.minimum(E[:, 0], E[:, 1]), np.maximum(E[:, 0], E[:, 1])
        uk, inv = np.unique(a * N + b, return_inverse=True)
        ly = np.zeros(len(uk)); np.maximum.at(ly, inv, yr)
        fy = np.full(len(uk), 9999.0); np.minimum.at(fy, inv, yr)
        sw = np.zeros(len(uk)); np.add.at(sw, inv, Wt.astype(np.float64))
        u, v = uk // N, uk % N
        r, cc = np.r_[u, v], np.r_[v, u]
        self.Ay = ss.csr_matrix((np.r_[ly, ly], (r, cc)), shape=(N, N))
        self.Aw = ss.csr_matrix((np.r_[sw, sw], (r, cc)), shape=(N, N))
        self.edges = np.c_[u, v]
        deg = np.bincount(r, minlength=N)
        rec = np.bincount(r[np.r_[ly, ly] >= Y - 1], minlength=N)
        first = np.full(N, Y + 1.0); np.minimum.at(first, r, np.r_[fy, fy])
        self.node = np.c_[np.log1p(deg) / 5, np.log1p(rec) / 4, np.clip(Y + 1 - first, 0, 30) / 20].astype(np.float32)
        self.Y = Y
        A = ss.coo_matrix((np.ones(2 * len(u), np.int8), (r, cc)), shape=(N, N)).tocsr()
        A.data[:] = 1
        self.A = A


# ---------------------------------------------------------------------------------------------------------- subgraphs
def _khop(a, src, skip, rng):
    d, frontier = {src: 0}, [src]
    for h in (1, 2):
        nxt = []
        for w in frontier:
            nb = a.indices[a.indptr[w]:a.indptr[w + 1]]
            if len(nb) > K_PER_HOP:
                nb = rng.choice(nb, K_PER_HOP, replace=False)
            for y in nb:
                y = int(y)
                if (min(w, y), max(w, y)) == skip or y in d:
                    continue
                d[y] = h
                nxt.append(y)
        frontier = nxt
    return d


def subgraph(A, u, v):
    """Enclosing subgraph of (u, v) on adjacency A: (nodes [k] with u, v first, upper-triangular local edges without the
    pair's own edge, hop distance to u and to v capped at 3)."""
    u, v = int(u), int(v)
    skip = (min(u, v), max(u, v))
    rng = np.random.default_rng((u * 1_000_003 + v) % (2 ** 32))
    du, dv = _khop(A, u, skip, rng), _khop(A, v, skip, rng)
    others = [w for w in set(du) | set(dv) if w not in (u, v)]
    if len(others) > MAX_NODES - 2:
        key = np.array([min(du.get(w, 9), dv.get(w, 9)) for w in others], float) + rng.random(len(others)) * 0.5
        others = [others[i] for i in np.argsort(key)[:MAX_NODES - 2]]
    nodes = np.array([u, v] + others, dtype=np.int64)
    sub = ss.triu(A[nodes][:, nodes], 1).tocoo()
    e = np.stack([sub.row, sub.col], 1).astype(np.uint8)
    e = e[~((e[:, 0] == 0) & (e[:, 1] == 1))]
    hu = np.array([min(du.get(w, 3), 3) for w in nodes], np.int8)
    hv = np.array([min(dv.get(w, 3), 3) for w in nodes], np.int8)
    return nodes.astype(np.int32), e, hu, hv


def item(g, sub, tok):
    """Model inputs of one pair: node features [k, 13 without the anchor flag], adjacency, edge features, global token."""
    nodes, e, hu, hv = sub
    nodes, e = nodes.astype(np.int64), e.astype(np.int64)
    k = len(nodes)
    A = np.zeros((k, k), np.int8)
    A[e[:, 0], e[:, 1]] = 1
    A[e[:, 1], e[:, 0]] = 1
    ly = g.Ay[nodes][:, nodes].toarray()
    sw = g.Aw[nodes][:, nodes].toarray()
    A[0, 1] = A[1, 0] = 0
    ef = np.stack([np.where(A > 0, np.clip(g.Y - ly, 0, 30) / 10, 0), np.where(A > 0, np.log1p(sw), 0)], -1).astype(np.float32)
    hop = np.zeros((k, 8), np.float32)
    hop[np.arange(k), hu] = 1
    hop[np.arange(k), 4 + hv] = 1
    return np.c_[hop, g.node[nodes]], A, ef, tok


def token(F52, mu, sd):
    """Global token: the 52 columns rounded through float32, (x - mu) / sd, clipped to +-5."""
    x = np.asarray(F52, np.float64).astype(np.float32).astype(np.float64)
    return np.clip((x - mu) / sd, -5, 5).astype(np.float32)


def collate(its, dev):
    m = max(len(x[0]) for x in its)
    bs = len(its)
    X = torch.zeros(bs, m, 13); E = torch.zeros(bs, m, m, 4); M = torch.zeros(bs, m, dtype=torch.bool)
    y = torch.as_tensor(np.stack([x[3] for x in its]))
    for b, (xn, A, ef, _) in enumerate(its):
        k = len(xn)
        X[b, :k, :8] = torch.as_tensor(xn[:, :8]); X[b, :k, 10:] = torch.as_tensor(xn[:, 8:]); M[b, :k] = True
        E[b, :k, :k, :2] = F.one_hot(torch.as_tensor(A, dtype=torch.long), 2).float()
        E[b, :k, :k, 2:] = torch.as_tensor(ef)
    X[:, :, 8] = 1; X[:, :2, 8] = 0; X[:, :2, 9] = 1                       # anchor flag one-hot
    off = M.unsqueeze(1) & M.unsqueeze(2) & ~torch.eye(m, dtype=torch.bool).unsqueeze(0)
    off[:, 0, 1] = off[:, 1, 0] = False
    E = E * off.unsqueeze(-1).float()
    X = X * M.unsqueeze(-1).float()
    return X.to(dev), E.to(dev), y.to(dev), M.to(dev)


@torch.no_grad()
def score(model, g, subs, F52, mu, sd, dev='cpu', batch=256):
    """rho of one twin for every pair: subs = list of subgraph() tuples, F52 [m, 52]."""
    tok = token(F52, mu, sd)
    out = np.zeros(len(subs), np.float32)
    for i in range(0, len(subs), batch):
        X, E, y, M = collate([item(g, subs[j], tok[j]) for j in range(i, min(i + batch, len(subs)))], dev)
        out[i:i + batch] = model(X, E, y, M).cpu().numpy()
    return out
