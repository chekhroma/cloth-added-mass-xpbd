# Solver settings and material parameter containers
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .mesh import Scene

G = 9.81

@dataclass
class Kappa:
    dt: float = 1 / 60
    substeps: int = 1
    iterations: int = 4

    @property
    def h(self):
        return self.dt / self.substeps

    def label(self):
        return f"dt1/{round(1 / self.dt)}_s{self.substeps}_i{self.iterations}"

@dataclass
class Material:
    w: float = 0.25
    mu: float = 0.0
    stretch_compliance: float = 2e-7
    bend_compliance: float = 2e-4
    c: float = 0.0
    B: float | None = None
    damping: float = 0.0
    drag_cd: float = 0.0
    drag_lin: float = 0.0
    rho_air: float = 1.2
    g: float = G
    tension_only: bool = False
    mu_field: object = None
    mu_field_label: str = ""

    @property
    def s(self):
        return self.w / (self.w + self.mu)

    def mu_total(self, n1):
        m = np.full(n1, float(self.mu))
        if self.mu_field is not None:
            f = np.asarray(self.mu_field, np.float64)
            if f.shape != (n1,):
                raise ValueError(f"mu_field has shape {f.shape}, expected ({n1},)")
            if np.any(f < 0) or not np.all(np.isfinite(f)):
                raise ValueError("mu_field must be finite and >= 0")
            m = m + f
        return m

    @property
    def bending_B(self):
        return self.B if self.B is not None else self.w * self.g * self.c ** 3

    def asdict(self):
        d = asdict(self)
        d.update(s=self.s, bending_B=self.bending_B)
        if self.mu_field is not None:
            import hashlib
            f = np.ascontiguousarray(np.asarray(self.mu_field, np.float64))
            d["mu_field"] = dict(n=int(f.size), mean=float(f.mean()), min=float(f.min()), max=float(f.max()),
                                 sha256=hashlib.sha256(f.tobytes()).hexdigest(), label=self.mu_field_label)
        return d

def per_copy(mat, copies):
    mats = list(mat) if isinstance(mat, (list, tuple)) else [mat] * copies
    if len(mats) != copies:
        raise ValueError("one Material per copy")
    if len({m.damping for m in mats}) > 1 or len({m.g for m in mats}) > 1:
        raise ValueError("damping and g must be shared within a batch")
    return mats

def build_arrays(sc: Scene, mats, dtype=np.float32):
    mats = per_copy(mats, sc.copies)
    n1 = sc.n // sc.copies
    T = sc.topo
    area = T.area if dtype == np.float32 else T.area.astype(np.float64)
    invmass = np.zeros(sc.n, dtype)
    gscale = np.zeros(sc.n, dtype)
    dlin = np.zeros(sc.n, dtype)
    dquad = np.zeros(sc.n, dtype)
    for k, m in enumerate(mats):
        sl = slice(k * n1, (k + 1) * n1)
        if m.mu_field is None:
            wt = float(m.w + m.mu)
            gs = m.s
        else:
            wt = m.w + m.mu_total(n1)
            gs = m.w / wt
            if dtype == np.float32:
                wt = wt.astype(np.float32)
        if dtype == np.float32:
            mass = np.maximum(area[sl] * wt, 1e-7)
            invmass[sl] = (1 / mass).astype(np.float32)
        else:
            invmass[sl] = 1.0 / np.maximum(area[sl] * wt, 1e-7)
        gscale[sl] = gs
        dlin[sl] = m.drag_lin / wt
        dquad[sl] = 0.5 * m.rho_air * m.drag_cd / wt
    invmass[sc.pinned] = 0

    ecopy = T.edges[:, 0] // n1
    st = np.array([m.stretch_compliance for m in mats])[ecopy]
    sb = np.array([m.bend_compliance for m in mats])[ecopy]
    uni = (np.array([m.tension_only for m in mats])[ecopy] & (T.kind == 0)).astype(np.int32)
    if dtype == np.float32 and len(set(st)) == 1 and len(set(sb)) == 1:
        compliance = np.where(T.kind == 0, float(st[0]), float(sb[0])).astype(np.float32)
    else:
        compliance = np.where(T.kind == 0, st, sb).astype(dtype)

    if len(T.hinges):
        hcopy = T.hinges[:, 2] // n1
        Bv = np.array([m.bending_B for m in mats])[hcopy]
        kh = Bv * T.hinge_rest_len ** 2 / T.hinge_rest_area
        if T.hinge_weight is not None:
            kh = kh * T.hinge_weight
        hcomp = np.where(kh > 0, 1.0 / np.maximum(kh, 1e-300), np.inf).astype(dtype)
    else:
        hcomp = np.zeros(0, dtype)
    return dict(invmass=invmass, gscale=gscale.astype(dtype), drag_lin=dlin, drag_quad=dquad,
                compliance=compliance, unilateral=uni, hinge_compliance=hcomp, damping=mats[0].damping, g=mats[0].g,
                drag_on=int(any(m.drag_cd > 0 or m.drag_lin > 0 for m in mats)))
