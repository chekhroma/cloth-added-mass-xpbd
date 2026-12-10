# Three-dimensional quasi-vortex-lattice added-mass operator
import itertools
from dataclasses import dataclass, field

import numpy as np

def _segment_normal_velocity(P, A, B):
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    crx = r1[..., 1] * r2[..., 2] - r1[..., 2] * r2[..., 1]
    cry = r1[..., 2] * r2[..., 0] - r1[..., 0] * r2[..., 2]
    crz = r1[..., 0] * r2[..., 1] - r1[..., 1] * r2[..., 0]
    cr2 = crx * crx + cry * cry + crz * crz
    n1 = np.sqrt(np.sum(r1 * r1, -1))
    n2 = np.sqrt(np.sum(r2 * r2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        dot = np.sum(r0 * (r1 / n1[..., None] - r2 / n2[..., None]), -1)
        l2 = np.sum(r0 * r0, -1)
        ok = cr2 > 1e-24 * l2 * l2
        out = np.where(ok, crz * dot / (4 * np.pi * np.where(ok, cr2, 1.0)), 0.0)
    return out

def influence_matrix(colloc, rings, chunk_elems=3_000_000):
    colloc = np.asarray(colloc, float)
    rings = np.asarray(rings, float)
    nc, nr = colloc.shape[0], rings.shape[0]
    A = np.zeros((nc, nr))
    step = max(1, int(chunk_elems // max(nr, 1)))
    for c0 in range(0, nc, step):
        P = colloc[c0:c0 + step]
        acc = np.zeros((P.shape[0], nr))
        for k in range(4):
            acc += _segment_normal_velocity(P, rings[:, k], rings[:, (k + 1) % 4])
        A[c0:c0 + step] = acc
    return A

@dataclass
class Lattice:
    rings: np.ndarray
    colloc: np.ndarray
    weights: np.ndarray
    xc: np.ndarray = None
    zc: np.ndarray = None
    kind: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.rings.shape[0]

def _signed_area(r):
    x, y = r[:, :, 0], r[:, :, 1]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)

def _orient_ccw(rings):
    a = _signed_area(rings)
    rings = rings.copy()
    neg = a < 0
    rings[neg] = rings[neg][:, ::-1, :]
    return rings, np.abs(a)

def cheb_vortex_nodes(N):
    k = np.arange(1, N + 1)
    return -np.cos((2 * k - 1) * np.pi / (2 * N))

def cheb_colloc_nodes(N):
    j = np.arange(1, N)
    return -np.cos(j * np.pi / N)

def _tensor_lattice(xv, zv, xc, zc, n0, kind):
    nx, nz = len(xv) - 1, len(zv) - 1
    X0, Z0 = np.meshgrid(xv[:-1], zv[:-1], indexing="ij")
    X1, Z1 = np.meshgrid(xv[1:], zv[1:], indexing="ij")
    nn = np.full_like(X0, n0)
    corners = np.stack([np.stack([X0, Z0, nn], -1), np.stack([X1, Z0, nn], -1),
                        np.stack([X1, Z1, nn], -1), np.stack([X0, Z1, nn], -1)], axis=2)
    rings = corners.reshape(nx * nz, 4, 3)
    XC, ZC = np.meshgrid(xc, zc, indexing="ij")
    colloc = np.stack([XC.ravel(), ZC.ravel(), np.full(XC.size, n0)], -1)
    w = (np.diff(xv)[:, None] * np.diff(zv)[None, :]).ravel()
    return Lattice(rings=rings, colloc=colloc, weights=w, xc=np.asarray(xc), zc=np.asarray(zc), kind=kind)

def rect_qvlm(W, L, Nx, Nz, x0=0.0, z0=0.0, n0=0.0):
    xv = x0 + 0.5 * W * cheb_vortex_nodes(Nx)
    xc = x0 + 0.5 * W * cheb_colloc_nodes(Nx)
    zv = z0 + 0.5 * L * (1 + cheb_vortex_nodes(Nz))
    zc = z0 + 0.5 * L * (1 + cheb_colloc_nodes(Nz))
    lat = _tensor_lattice(xv, zv, xc, zc, n0, "rect_qvlm")
    lat.meta = dict(W=W, L=L, Nx=Nx, Nz=Nz, x0=x0, z0=z0, n0=n0)
    return lat

def rect_uniform(W, L, nx, nz, x0=0.0, z0=0.0, n0=0.0):
    xv = np.linspace(x0 - W / 2, x0 + W / 2, nx + 1)
    zv = np.linspace(z0, z0 + L, nz + 1)
    lat = _tensor_lattice(xv, zv, 0.5 * (xv[1:] + xv[:-1]), 0.5 * (zv[1:] + zv[:-1]), n0, "rect_uniform")
    lat.meta = dict(W=W, L=L, nx=nx, nz=nz, x0=x0, z0=z0, n0=n0)
    return lat

def ellipse_qvlm(a, b, Nr, Nt, n0=0.0):
    if Nr % 2 == 0:
        raise ValueError("Nr must be odd")
    rv = cheb_vortex_nodes(Nr)
    rv[(Nr - 1) // 2] = 0.0
    rc = cheb_colloc_nodes(Nr)
    tv = np.linspace(0.0, np.pi, Nt + 1)
    tc = 0.5 * (tv[1:] + tv[:-1])
    P = lambda r, t: np.stack([a * r * np.cos(t), b * r * np.sin(t), np.full(np.broadcast(r, t).shape, n0)], -1)
    rings, col = [], []
    for i in range(Nr - 1):
        for m in range(Nt):
            rings.append([P(rv[i], tv[m]), P(rv[i + 1], tv[m]), P(rv[i + 1], tv[m + 1]), P(rv[i], tv[m + 1])])
            col.append(P(rc[i], tc[m]))
    rings, area = _orient_ccw(np.array(rings, float))
    return Lattice(rings=rings, colloc=np.array(col, float), weights=area, kind="ellipse_qvlm",
                   meta=dict(a=a, b=b, Nr=Nr, Nt=Nt))

@dataclass(frozen=True)
class Plane:
    axis: int
    position: float

def image_transforms(planes, order=1):
    planes = list(planes)
    if not planes or order < 1:
        return []
    seen = {}
    frontier = [(np.ones(3), np.zeros(3), -1)]
    for _ in range(order):
        new = []
        for s, t, last in frontier:
            for k, pl in enumerate(planes):
                if k == last:
                    continue
                s2 = s.copy(); t2 = t.copy()
                ax = pl.axis

                s2[ax] = -s2[ax]
                t2[ax] = 2 * pl.position - t2[ax]
                key = tuple(np.round(np.r_[s2, t2], 12))
                if np.all(s2 == 1) and np.allclose(t2, 0):
                    continue
                if key not in seen:
                    seen[key] = (s2, t2)
                    new.append((s2, t2, k))
        frontier = new
    out = []
    for s, t in seen.values():
        parity = int(np.sum(s < 0) % 2)
        out.append((s, t, parity))
    return out

def image_rings(rings, s, t, parity):
    r = rings * s + t
    if parity == 1:
        r = r[:, ::-1, :]
    return r

class AddedMassOperator:

    def __init__(self, lattices, planes=(), image_order=1):
        if isinstance(lattices, Lattice):
            lattices = [lattices]
        self.lattices = list(lattices)
        self.planes = tuple(planes)
        self.image_order = image_order
        self.colloc = np.concatenate([l.colloc for l in self.lattices])
        self.rings = np.concatenate([l.rings for l in self.lattices])
        self.weights = np.concatenate([l.weights for l in self.lattices])
        self.offsets = np.cumsum([0] + [l.n for l in self.lattices])
        A = influence_matrix(self.colloc, self.rings)
        self.transforms = image_transforms(self.planes, image_order)
        for s, t, par in self.transforms:
            A += influence_matrix(self.colloc, image_rings(self.rings, s, t, par))
        self.A = A
        self.DAinv = self.weights[:, None] * np.linalg.inv(A)

    @property
    def asymmetry(self):
        D = self.DAinv
        return float(np.linalg.norm(D - D.T) / np.linalg.norm(D))

    def matrix(self, Phi):
        X = Phi.T @ (self.DAinv @ Phi)
        return 0.5 * (X + X.T)

    def energy_coefficient(self, v):
        v = np.asarray(v, float)
        return float(v @ (self.DAinv @ v))

def added_mass_coefficient(lattice, vfun=None, planes=(), image_order=1):
    op = AddedMassOperator(lattice, planes, image_order)
    x, y = op.colloc[:, 0], op.colloc[:, 1]
    v = np.ones_like(x) if vfun is None else vfun(x, y)
    return op.energy_coefficient(v)

def strip_added_mass_matrix_2d(a, N):
    t = a * cheb_vortex_nodes(N)
    x = a * cheb_colloc_nodes(N)
    G = 1.0 / (2 * np.pi * (x[:, None] - t[None, :]))
    D = np.zeros((N, N - 1))
    for j in range(N - 1):
        D[j, j] = -1.0
        D[j + 1, j] = 1.0
    A = G @ D
    Mm = np.diff(t)[:, None] * np.linalg.inv(A)
    if np.trace(Mm) < 0:
        Mm = -Mm
    return x, 0.5 * (Mm + Mm.T)
