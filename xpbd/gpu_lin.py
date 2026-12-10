# GPU evaluation of discrete equilibrium and step-map tangents
from __future__ import annotations

import time

import numpy as np

from .env import init_warp
from .reference import Reference

wp = init_warp()
from . import kernels64 as K

class GPUProjector:
    def __init__(self, ref: Reference, device="cuda:0", batch=1024, use_graph=True):

        self.ref, self.device, self.batch = ref, device, batch
        d = device
        sc = ref.sc
        self.n = sc.n
        f64 = wp.float64
        self.invm = wp.array(ref.w.astype(np.float64), dtype=f64, device=d)
        self.pinned = wp.array(ref.pinned.astype(np.int32), dtype=int, device=d)
        self.edges = wp.array(ref.E.astype(np.int32), dtype=wp.vec2i, device=d)
        self.rest = wp.array(ref.rest, dtype=f64, device=d)
        self.comp = wp.array(ref.comp, dtype=f64, device=d)
        self.uni = wp.array(ref.uni.astype(np.int32), dtype=int, device=d)
        self.groups = [wp.array(g.astype(np.int32), dtype=int, device=d) for g in ref.groups]
        self.ne = len(ref.E)
        self.nh = len(ref.H)
        if ref.use_hinges:
            self.hinges = wp.array(ref.H.astype(np.int32), dtype=wp.vec4i, device=d)
            self.hcomp = wp.array(np.asarray(ref.hcomp, np.float64), dtype=f64, device=d)
            self.hgroups = [wp.array(g.astype(np.int32), dtype=int, device=d) for g in ref.hgroups]
        self.collider = ref.collider
        self.x = wp.zeros(self.n, dtype=wp.vec3d, device=d)
        self.lam = wp.zeros(max(self.ne, 1), dtype=f64, device=d)
        self.hlam = wp.zeros(max(self.nh, 1), dtype=f64, device=d)
        self.h = f64(ref.h)
        self.use_graph = use_graph and wp.get_device(d).is_cuda
        self._graphs = {}

    def _iterate(self, iterations, tangents):
        d = self.device
        h = self.h
        B = tangents[0].shape[0] if tangents is not None else 0
        for _ in range(iterations):
            for g in self.groups:
                if tangents is not None:
                    wp.launch(K.edges_tan, (B, g.shape[0]), [self.x, self.invm, self.edges, self.rest, self.comp,
                                                             self.uni, self.lam, g, h, tangents[0], tangents[1]],
                              device=d)
                wp.launch(K.edges_base, g.shape[0], [self.x, self.invm, self.edges, self.rest, self.comp, self.uni,
                                                     self.lam, g, h], device=d)
            if self.ref.use_hinges:
                for g in self.hgroups:
                    if tangents is not None:
                        wp.launch(K.hinges_tan, (B, g.shape[0]), [self.x, self.invm, self.hinges, self.hcomp,
                                                                  self.hlam, g, h, tangents[0], tangents[2]],
                                  device=d)
                    wp.launch(K.hinges_base, g.shape[0], [self.x, self.invm, self.hinges, self.hcomp, self.hlam, g,
                                                          h], device=d)
            if self.collider is not None:
                c = self.collider
                args = [self.x, self.pinned, wp.float64(c["y"]), wp.float64(c["z"]), wp.float64(c["radius"])]
                if tangents is not None:
                    wp.launch(K.cylinder_tan, (B, self.n), args + [tangents[0]], device=d)
                wp.launch(K.cylinder_base, self.n, args, device=d)

    def _reset(self, p):
        self.x.assign(np.ascontiguousarray(p, np.float64))
        self.lam.zero_()
        self.hlam.zero_()

    def project(self, p, iterations=None):
        it = self.ref.kappa.iterations if iterations is None else iterations
        self._reset(p)
        if not self.use_graph:
            self._iterate(it, None)
            return self.x.numpy()
        g = self._graphs.get(it)
        if g is None:
            self._iterate(it, None)
            self._reset(p)
            with wp.ScopedCapture(device=self.device) as cap:
                self._iterate(it, None)
            g = self._graphs[it] = cap.graph
        wp.capture_launch(g)
        return self.x.numpy()

    def jacobian_projection(self, x_eq, dofs, iterations=None):
        it = self.ref.kappa.iterations if iterations is None else iterations
        sel = np.asarray(dofs)
        m = len(sel)
        p_eq = self.ref.p_static(np.asarray(x_eq, np.float64))
        vid_all = wp.array((sel // 3).astype(np.int32), dtype=int, device=self.device)
        comp_all = wp.array((sel % 3).astype(np.int32), dtype=int, device=self.device)
        J = np.zeros((m, m))
        B = min(self.batch, m)
        dx = wp.zeros((B, self.n), dtype=wp.vec3d, device=self.device)
        dlam = wp.zeros((B, max(self.ne, 1)), dtype=wp.float64, device=self.device)
        dhlam = wp.zeros((B, max(self.nh, 1)), dtype=wp.float64, device=self.device)
        out = wp.zeros((B, m), dtype=wp.float64, device=self.device)
        for c0 in range(0, m, B):
            k = min(B, m - c0)
            dx.zero_()
            dlam.zero_()
            dhlam.zero_()
            vid = wp.array((sel[c0:c0 + k] // 3).astype(np.int32), dtype=int, device=self.device)
            cmp = wp.array((sel[c0:c0 + k] % 3).astype(np.int32), dtype=int, device=self.device)
            wp.launch(K.seed_unit, k, [dx, vid, cmp], device=self.device)
            self._reset(p_eq)
            self._iterate(it, (dx, dlam, dhlam))
            wp.launch(K.gather_dofs, (k, m), [dx, vid_all, comp_all, out], device=self.device)
            J[:, c0:c0 + k] = out.numpy()[:k].T
        return J

def ringdown64(ref: Reference, x0, v0, nframes, sensor_ids, proj=None):
    proj = proj or GPUProjector(ref)
    x = np.asarray(x0, np.float64).copy()
    v = np.asarray(v0, np.float64).copy()
    h = ref.h
    out = np.zeros((nframes + 1, len(sensor_ids), 3))
    out[0] = x[sensor_ids]
    for k in range(1, nframes + 1):
        for _ in range(ref.kappa.substeps):
            xn = proj.project(ref.predict(x, v))
            v = (xn - x) / h
            x = xn
        out[k] = x[sensor_ids]
    return out, x, v

def equilibrium_gpu(ref: Reference, x0=None, tol=1e-13, max_iter=200000, m=30, stall_window=2000, proj=None):
    proj = proj or GPUProjector(ref)
    x = (ref.sc.v0 if x0 is None else x0).astype(np.float64).copy()
    free = ref.free
    t0 = time.time()

    def G(xf):
        xx = x.copy()
        xx[free] = xf.reshape(-1, 3)
        return proj.project(ref.p_static(xx))[free].ravel()

    xk = x[free].ravel().copy()
    dF, dG = [], []
    f_prev = g_prev = None
    best = (np.inf, xk.copy())
    best_at = [(0, np.inf)]
    res, k, stalled = np.inf, 0, False
    for k in range(max_iter):
        gk = G(xk)
        fk = gk - xk
        res = float(np.abs(fk).max())
        if res < best[0]:
            best = (res, gk.copy())
        if best[0] < best_at[-1][1] / 10:
            best_at.append((k, best[0]))
        if k - best_at[-1][0] > stall_window:
            stalled = True
            break
        if res < tol:
            xk = gk
            break
        if f_prev is not None:
            dF.append(fk - f_prev)
            dG.append(gk - g_prev)
            if len(dF) > m:
                dF.pop(0)
                dG.pop(0)
        f_prev, g_prev = fk, gk
        if dF:
            gam = np.linalg.lstsq(np.stack(dF, 1), fk, rcond=None)[0]
            xn = gk - np.stack(dG, 1) @ gam
            if not np.all(np.isfinite(xn)) or res > 1e3 * best[0]:
                dF.clear()
                dG.clear()
                xn = best[1].copy()
            xk = xn
        else:
            xk = gk
    if res >= tol:
        xk, res = best[1], best[0]
    x[free] = xk.reshape(-1, 3)

    r = float(np.abs(ref.project(ref.p_static(x)) - x)[free].max())
    return x, dict(iterations=k + 1, residual=r, residual_gpu_map=res, stalled=stalled, seconds=time.time() - t0,
                   method="anderson_gpu")

def equilibrium_newton_gpu(ref: Reference, x0, planar=True, tol=1e-13, max_newton=8, proj=None):
    from .linearize import free_dofs
    proj = proj or GPUProjector(ref)
    t0 = time.time()
    x = np.asarray(x0, np.float64).copy()
    dofs = free_dofs(ref, (0, 1)) if planar else free_dofs(ref)
    hist = []
    for _ in range(max_newton):
        F = (ref.project(ref.p_static(x)) - x).reshape(-1)[dofs]
        r = float(np.abs(F).max())
        hist.append(r)
        if r < tol:
            break
        J = proj.jacobian_projection(x, dofs)
        dx = np.linalg.solve(J - np.eye(len(dofs)), -F)
        step, accepted = 1.0, False
        for _ in range(10):
            xt = x.reshape(-1).copy()
            xt[dofs] += step * dx
            xt = xt.reshape(-1, 3)
            rt = float(np.abs((ref.project(ref.p_static(xt)) - xt).reshape(-1)[dofs]).max())
            if rt < r:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        x = xt
    r = float(np.abs(ref.project(ref.p_static(x)) - x)[ref.free].max())
    return x, dict(iterations=len(hist), residual=r, newton_residuals=hist, seconds=time.time() - t0,
                   method="newton_gpu_jacobian")
