# Float64 NumPy reference XPBD step map
from __future__ import annotations

import numpy as np

from .mesh import Scene
from .params import Kappa, build_arrays, per_copy

def _sqrt_dot(d):
    return np.sqrt(np.sum(d * d, axis=-1))

def _abs_cs(z):
    return z * np.sign(np.real(z)) if np.iscomplexobj(z) else np.abs(z)

def _atan2_cs(y, x):
    if not (np.iscomplexobj(y) or np.iscomplexobj(x)):
        return np.arctan2(y, x)
    xr, yr = np.real(x), np.real(y)
    xs = np.where(np.abs(xr) > 0, x, 1e-300)
    base = np.arctan(y / xs)
    return base + np.where(xr < 0, np.where(yr >= 0, np.pi, -np.pi), 0.0)

def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)

def hinge_angle_grad(x1, x2, x3, x4):
    E = x4 - x3
    el = _sqrt_dot(E)
    N1 = _cross(x1 - x3, x1 - x4)
    N2 = _cross(x2 - x4, x2 - x3)
    s1 = np.sum(N1 * N1, -1)
    s2 = np.sum(N2 * N2, -1)
    ok = (np.real(el) > 1e-9) & (np.real(s1) > 1e-20) & (np.real(s2) > 1e-20)
    el_ = np.where(ok, el, 1.0)
    s1_ = np.where(ok, s1, 1.0)
    s2_ = np.where(ok, s2, 1.0)
    n1 = N1 / np.sqrt(s1_)[..., None]
    n2 = N2 / np.sqrt(s2_)[..., None]
    eh = E / el_[..., None]
    theta = _atan2_cs(np.sum(_cross(n2, n1) * eh, -1), np.sum(n1 * n2, -1))
    u1 = N1 * (el_ / s1_)[..., None]
    u2 = N2 * (el_ / s2_)[..., None]
    u3 = (N1 * (np.sum((x1 - x4) * E, -1) / (el_ * s1_))[..., None]
          + N2 * (np.sum((x2 - x4) * E, -1) / (el_ * s2_))[..., None])
    u4 = (N1 * (-np.sum((x1 - x3) * E, -1) / (el_ * s1_))[..., None]
          + N2 * (-np.sum((x2 - x3) * E, -1) / (el_ * s2_))[..., None])
    return theta, (u1, u2, u3, u4), ok

class Reference:
    def __init__(self, scene: Scene, kappa: Kappa, material):
        self.sc, self.kappa = scene, kappa
        self.mats = per_copy(material, scene.copies)
        A = build_arrays(scene, self.mats, np.float64)
        T = scene.topo
        self.w = A["invmass"]
        self.gs = A["gscale"]
        self.dlin = A["drag_lin"]
        self.dquad = A["drag_quad"]
        self.drag_on = A["drag_on"]
        self.damping = A["damping"]
        self.gvec = np.array([0.0, -A["g"], 0.0])
        self.E = T.edges.astype(np.int64)
        self.rest = T.rest.astype(np.float64)
        self.comp = A["compliance"].astype(np.float64)
        self.uni = A["unilateral"].astype(bool)
        self.use_uni = bool(self.uni.any())
        self.groups = [np.asarray(g, np.int64) for g in T.groups]
        self.H = T.hinges.astype(np.int64)
        self.hcomp = A["hinge_compliance"]
        self.hgroups = [np.asarray(g, np.int64) for g in T.hinge_groups]
        self.use_hinges = len(self.H) > 0
        self.pinned = scene.pinned.copy()
        self.free = ~self.pinned
        self.targets = scene.v0.astype(np.float64)
        self.faces = scene.faces.astype(np.int64)
        from scipy.sparse import csr_matrix
        nf = len(self.faces)
        self.S_vf = csr_matrix((np.ones(3 * nf), (self.faces.ravel(), np.repeat(np.arange(nf), 3))),
                               shape=(scene.n, nf))
        self.collider = scene.collider

    @property
    def h(self):
        return self.kappa.h

    def normals(self, x):
        f = self.faces
        a = x[..., f[:, 0], :]
        fn = _cross(x[..., f[:, 1], :] - a, x[..., f[:, 2], :] - a)
        m = len(f)
        fm = np.moveaxis(fn, -2, 0).reshape(m, -1)
        acc = np.moveaxis((self.S_vf @ fm).reshape((self.sc.n,) + fn.shape[:-2] + (3,)), 0, -2)
        ln = _sqrt_dot(acc)
        ok = np.real(ln) > 0
        return np.where(ok[..., None], acc / np.where(ok, ln, 1.0)[..., None], acc)

    def predict(self, x, v):
        h = self.h
        v = v * np.exp(-self.damping * h) + self.gvec * (self.gs * h)[:, None]
        if self.drag_on:
            n = self.normals(x)
            vn = np.sum(v * n, axis=-1)
            vn1 = vn * np.exp(-self.dlin * h)
            vn2 = vn1 / (1.0 + self.dquad * _abs_cs(vn1) * h)
            v = v + (vn2 - vn)[..., None] * n
        p = np.where(self.pinned[:, None], self.targets, x + v * h)
        return p

    def project(self, p, iterations=None):
        x = p.copy()
        h = self.h
        it = self.kappa.iterations if iterations is None else iterations
        lam = np.zeros(x.shape[:-2] + (len(self.E),), dtype=x.dtype)
        hlam = np.zeros(x.shape[:-2] + (len(self.H),), dtype=x.dtype)
        for _ in range(it):
            for g in self.groups:
                i, j = self.E[g, 0], self.E[g, 1]
                wi, wj = self.w[i], self.w[j]
                d = x[..., i, :] - x[..., j, :]
                L = _sqrt_dot(d)
                alpha = self.comp[g] / (h * h)
                ok = (wi + wj > 0.0) & (np.real(L) > 1e-8)
                Ls = np.where(ok, L, 1.0)
                dl = np.where(ok, (-(L - self.rest[g]) - alpha * lam[..., g]) / (wi + wj + alpha), 0.0)
                if self.use_uni:
                    clamp = self.uni[g] & (np.real(lam[..., g] + dl) > 0.0)
                    dl = np.where(clamp, -lam[..., g], dl)
                lam[..., g] = lam[..., g] + dl
                n = d / Ls[..., None]
                x[..., i, :] = x[..., i, :] + (wi * dl)[..., None] * n
                x[..., j, :] = x[..., j, :] - (wj * dl)[..., None] * n
            if self.use_hinges:
                for g in self.hgroups:
                    x, hlam = self._hinge_group(x, hlam, g)
            if self.collider is not None:
                x = self._cylinder(x)
        return x

    def _hinge_group(self, x, hlam, g):
        h = self.h
        q = self.H[g]
        i1, i2, i3, i4 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        x1, x2, x3, x4 = (x[..., k, :] for k in (i1, i2, i3, i4))
        theta, (u1, u2, u3, u4), ok = hinge_angle_grad(x1, x2, x3, x4)
        w1, w2, w3, w4 = self.w[i1], self.w[i2], self.w[i3], self.w[i4]
        alpha = self.hcomp[g] / (h * h)
        den = (w1 * np.sum(u1 * u1, -1) + w2 * np.sum(u2 * u2, -1) + w3 * np.sum(u3 * u3, -1)
               + w4 * np.sum(u4 * u4, -1) + alpha)
        ok = ok & (np.real(den) > 0)
        dl = np.where(ok, (-theta - alpha * hlam[..., g]) / np.where(ok, den, 1.0), 0.0)
        hlam[..., g] = hlam[..., g] + dl
        x[..., i1, :] = x1 + (w1 * dl)[..., None] * u1
        x[..., i2, :] = x2 + (w2 * dl)[..., None] * u2
        x[..., i3, :] = x3 + (w3 * dl)[..., None] * u3
        x[..., i4, :] = x4 + (w4 * dl)[..., None] * u4
        return x, hlam

    def _cylinder(self, x):
        c = self.collider
        dy = x[..., 1] - c["y"]
        dz = x[..., 2] - c["z"]
        r = np.sqrt(dy * dy + dz * dz)
        hit = (np.real(r) < c["radius"]) & (np.real(r) > 1e-9) & self.free
        sc = np.where(hit, c["radius"] / np.where(hit, r, 1.0), 1.0)
        x = x.copy()
        x[..., 1] = np.where(hit, c["y"] + dy * sc, x[..., 1])
        x[..., 2] = np.where(hit, c["z"] + dz * sc, x[..., 2])
        return x

    def substep(self, x, v):
        p = self.predict(x, v)
        xn = self.project(p)
        return xn, (xn - x) / self.h

    def frame(self, x, v):
        for _ in range(self.kappa.substeps):
            x, v = self.substep(x, v)
        return x, v

    def p_static(self, x):
        return self.predict(x, np.zeros_like(x))
