# Cubic Hermite finite-element nodes and basis functions
import numpy as np

_GP, _GW = np.polynomial.legendre.leggauss(6)
_GP = 0.5 * (_GP + 1.0)
_GW = 0.5 * _GW

def shape_functions(xi, h):
    xi = np.atleast_1d(np.asarray(xi, float))
    N = np.stack([1 - 3 * xi**2 + 2 * xi**3,
                  h * (xi - 2 * xi**2 + xi**3),
                  3 * xi**2 - 2 * xi**3,
                  h * (-xi**2 + xi**3)])
    dN = np.stack([(-6 * xi + 6 * xi**2) / h,
                   1 - 4 * xi + 3 * xi**2,
                   (6 * xi - 6 * xi**2) / h,
                   -2 * xi + 3 * xi**2])
    d2N = np.stack([(-6 + 12 * xi) / h**2,
                    (-4 + 6 * xi) / h,
                    (6 - 12 * xi) / h**2,
                    (-2 + 6 * xi) / h])
    return N, dN, d2N

class Mesh1D:

    def __init__(self, nodes):
        nodes = np.asarray(nodes, float)
        if nodes.ndim != 1 or len(nodes) < 2 or np.any(np.diff(nodes) <= 0):
            raise ValueError("nodes must be a strictly increasing 1-D array with >= 2 entries")
        self.nodes = nodes
        self.ne = len(nodes) - 1
        self.ndof = 2 * len(nodes)

    def matrices(self, weight=None):
        n = self.ndof
        M = np.zeros((n, n)); S = np.zeros((n, n)); K = np.zeros((n, n)); C = np.zeros((n, n))
        G = np.zeros((n, n)) if weight is not None else None
        for e in range(self.ne):
            a, b = self.nodes[e], self.nodes[e + 1]
            h = b - a
            N, dN, d2N = shape_functions(_GP, h)
            wq = _GW * h
            sl = slice(2 * e, 2 * e + 4)
            M[sl, sl] += (N * wq) @ N.T
            S[sl, sl] += (dN * wq) @ dN.T
            K[sl, sl] += (d2N * wq) @ d2N.T
            C[sl, sl] += (d2N * wq) @ N.T
            if G is not None:
                G[sl, sl] += (dN * (wq * weight(a + _GP * h))) @ dN.T
        return dict(M=M, S=S, K=K, C=C, G=G)

    def basis_at(self, pts, deriv=0):
        pts = np.atleast_1d(np.asarray(pts, float))
        tol = 1e-12 * (self.nodes[-1] - self.nodes[0])
        if np.any(pts < self.nodes[0] - tol) or np.any(pts > self.nodes[-1] + tol):
            raise ValueError("evaluation point outside the mesh")
        e = np.clip(np.searchsorted(self.nodes, pts, side="right") - 1, 0, self.ne - 1)
        h = self.nodes[e + 1] - self.nodes[e]
        xi = (pts - self.nodes[e]) / h
        E = np.zeros((len(pts), self.ndof))
        for p in range(len(pts)):
            N, dN, d2N = shape_functions(xi[p:p + 1], h[p])
            val = (N, dN, d2N)[deriv][:, 0]
            E[p, 2 * e[p]:2 * e[p] + 4] = val
        return E

def uniform_nodes(a, b, ne):
    return np.linspace(a, b, int(ne) + 1)

def graded_nodes(L, h_start, h_end, h_max, growth=1.15, n_min=4, n_samples=40001):
    s = np.linspace(0.0, L, n_samples)
    g1 = growth - 1.0
    hs = np.minimum(h_max, np.minimum(h_start + g1 * s, h_end + g1 * (L - s)))
    inv = 1.0 / hs
    F = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s))])
    n = max(n_min, int(np.ceil(F[-1])))
    nodes = np.interp(np.linspace(0.0, F[-1], n + 1), F, s)
    nodes[0] = 0.0
    nodes[-1] = L
    return nodes

def symmetric_graded_nodes(W, ne_uniform, edge_ratio=4.0, growth=1.25):
    h_max = W / ne_uniform
    if edge_ratio <= 1.0:
        n = int(ne_uniform) + int(ne_uniform) % 2
        return np.linspace(-W / 2, W / 2, n + 1)
    half = graded_nodes(W / 2, h_max / edge_ratio, h_max, h_max, growth=growth, n_min=2)
    left = -W / 2 + half
    return np.concatenate([left, -left[-2::-1]])
