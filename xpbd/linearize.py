# Discrete equilibrium and step-map linearisation for XPBD
from __future__ import annotations

import time

import numpy as np
from scipy import linalg

from .reference import Reference

def equilibrium(ref: Reference, x0=None, tol=1e-13, max_iter=200000, m=30, report_every=0, stall_window=600):
    x = (ref.sc.v0 if x0 is None else x0).astype(np.float64).copy()
    free = ref.free

    def G(xf):
        xx = x.copy()
        xx[free] = xf.reshape(-1, 3)
        return ref.project(ref.p_static(xx))[free].ravel()

    t0 = time.time()
    xk = x[free].ravel().copy()
    dF, dG = [], []
    f_prev = g_prev = None
    best = (np.inf, xk.copy())
    res = np.inf
    k = 0
    best_at = [(0, np.inf)]
    stalled = False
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
        if report_every and k % report_every == 0:
            print(f"   eq it {k} res {res:.3e}", flush=True)
        if res < tol:
            xk = gk
            break
        if f_prev is not None:
            dF.append(fk - f_prev)
            dG.append(gk - g_prev)
            if len(dF) > m:
                dF.pop(0); dG.pop(0)
        f_prev, g_prev = fk, gk
        if dF:
            Fm = np.stack(dF, 1)
            Gm = np.stack(dG, 1)
            gam = np.linalg.lstsq(Fm, fk, rcond=None)[0]
            xn = gk - Gm @ gam
            if not np.all(np.isfinite(xn)) or res > 1e3 * best[0]:
                dF.clear(); dG.clear(); xn = best[1].copy()
            xk = xn
        else:
            xk = gk
    if res >= tol:
        xk = best[1]
        res = best[0]
    x[free] = xk.reshape(-1, 3)

    r = float(np.abs(ref.project(ref.p_static(x)) - x)[free].max())
    return x, dict(iterations=k + 1, residual=r, stalled=stalled, seconds=time.time() - t0)

def equilibrium_newton(ref: Reference, x0, planar=True, tol=1e-13, max_newton=12, chunk=256, max_jac=None):
    from scipy.linalg import lu_factor, lu_solve
    t0 = time.time()
    x = np.asarray(x0, np.float64).copy()
    dofs = free_dofs(ref, (0, 1)) if planar else free_dofs(ref)
    hist = []
    lu, n_jac = None, 0
    for k in range(max_newton):
        F = (ref.project(ref.p_static(x)) - x).reshape(-1)[dofs]
        r = float(np.abs(F).max())
        hist.append(r)
        if r < tol:
            break
        if lu is None or max_jac is None or n_jac < max_jac:
            J = jacobian_projection(ref, x, dofs, chunk=chunk)
            lu = lu_factor(J - np.eye(len(dofs)))
            n_jac += 1
        dx = lu_solve(lu, -F)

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
    return x, dict(iterations=len(hist), residual=r, newton_residuals=hist, jacobians=n_jac,
                   seconds=time.time() - t0)

def free_dofs(ref: Reference, comps=(0, 1, 2)):
    ids = np.flatnonzero(ref.free)
    return (ids[:, None] * 3 + np.asarray(comps)[None, :]).ravel()

def is_planar_z(x_eq, ref):
    return bool(np.all(x_eq[:, 2] == 0.0))

def jacobian_state(ref: Reference, x_eq, dofs=None, chunk=256, eps=1e-20):
    sel = free_dofs(ref) if dofs is None else np.asarray(dofs)
    m = len(sel)
    n = ref.sc.n
    J = np.zeros((2 * m, 2 * m))
    for c0 in range(0, 2 * m, chunk):
        cols = np.arange(c0, min(2 * m, c0 + chunk))
        k = len(cols)
        X = np.repeat(x_eq.astype(np.complex128)[None], k, 0)
        V = np.zeros_like(X)
        Xf, Vf = X.reshape(k, -1), V.reshape(k, -1)
        r = np.arange(k)
        ix = cols < m
        Xf[r[ix], sel[cols[ix]]] += 1j * eps
        Vf[r[~ix], sel[cols[~ix] - m]] += 1j * eps
        Xn, Vn = ref.substep(Xf.reshape(k, n, 3), Vf.reshape(k, n, 3))
        J[:m, cols] = np.imag(Xn.reshape(k, -1)[:, sel]).T / eps
        J[m:, cols] = np.imag(Vn.reshape(k, -1)[:, sel]).T / eps
    return J, sel

def jacobian_projection(ref: Reference, x_eq, dofs, chunk=256, eps=1e-20, cols=None):
    sel = np.asarray(dofs)
    m = len(sel)
    n = ref.sc.n
    p_eq = ref.p_static(x_eq)
    colpos = np.arange(m) if cols is None else np.asarray(cols)
    J = np.zeros((m, len(colpos)))
    for c0 in range(0, len(colpos), chunk):
        idx = np.arange(c0, min(len(colpos), c0 + chunk))
        k = len(idx)
        P = np.repeat(p_eq.astype(np.complex128)[None], k, 0).reshape(k, -1)
        P[np.arange(k), sel[colpos[idx]]] += 1j * eps
        Xn = ref.project(P.reshape(k, n, 3))
        J[:, idx] = np.imag(Xn.reshape(k, -1)[:, sel]).T / eps
    return J

def velocity_factor(ref: Reference):
    h = ref.h
    d = np.exp(-ref.damping * h)
    if ref.drag_on:
        g = np.unique(ref.dlin[ref.free])
        if len(g) != 1:
            raise ValueError("non-uniform linear drag")
        d *= np.exp(-g[0] * h)
    return float(d)

def s_from_z(z, h):
    return np.log(z.astype(np.complex128)) / h

def fz_from_s(s):
    a = np.abs(s)
    return a / (2 * np.pi), np.where(a > 0, -np.real(s) / np.where(a > 0, a, 1), np.nan)

def eig_state(J, h):
    z, V = linalg.eig(J)
    return z, V

def z_from_nu(nu, d):
    b = nu * (1 + d)
    disc = np.sqrt(b * b - 4 * nu * d + 0j)
    return np.stack([(b + disc) / 2, (b - disc) / 2], 1)

def pole_table(z, h, nsub=1):
    s = s_from_z(z, h)
    keep = np.imag(s) > 0
    f, zeta = fz_from_s(s[keep])
    order = np.argsort(f)
    return dict(idx=np.flatnonzero(keep)[order], f=f[order], zeta=zeta[order], s=s[keep][order],
                z_frame_abs=np.abs(z[keep][order]) ** nsub)

def max_abs_eig(z):
    return float(np.max(np.abs(z))) if len(z) else np.nan

def zeta_cos_rule(theta):
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.log(np.cos(theta))
        return -lc / np.sqrt(theta ** 2 + lc ** 2)

def cos_rule(nu, d, h, tol=1e-12):
    nu = np.asarray(nu)
    Z = z_from_nu(nu, d)
    real = np.abs(np.imag(nu)) <= tol * np.maximum(np.abs(nu), 1e-300)
    z = Z.ravel()
    rr = np.repeat(real, 2)
    s = np.log(z.astype(np.complex128)) / h
    keep = np.imag(s) > 0
    f, zeta = fz_from_s(s[keep])
    theta = np.imag(s[keep]) * h
    zr = zeta_cos_rule(theta)
    order = np.argsort(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = zeta / zr - 1
    return dict(f=f[order], zeta=zeta[order], nu_real=rr[keep][order], zeta_rule=zr[order],
                rel_err=rel[order], d=float(d))

def cos_rule_summary(cr, f_dom=None, f_marks=(1.0, 1.5, 2.0, 5.0)):
    f, ok, err = cr["f"], cr["nu_real"], np.abs(cr["rel_err"])
    out = dict(d=cr["d"], n_poles=int(len(f)), n_complex_nu_poles=int(np.sum(~ok)),
               lowest_f_complex_nu=float(f[~ok].min()) if np.any(~ok) else None,
               index_first_complex=int(np.flatnonzero(~ok)[0]) if np.any(~ok) else None,
               n_lowest_all_real=int(np.flatnonzero(~ok)[0]) if np.any(~ok) else int(len(f)),
               max_rel_err_real_nu=float(err[ok].max()) if np.any(ok) else None,
               max_rel_err_complex_nu=float(np.nanmax(err[~ok])) if np.any(~ok) else None)
    for fm in f_marks:
        b = f <= fm
        out[f"max_rel_err_below_{fm:g}Hz"] = float(np.nanmax(err[b])) if np.any(b) else None
        out[f"all_real_below_{fm:g}Hz"] = bool(np.all(ok[b]))
    if f_dom is not None:
        k = int(np.argmin(np.abs(f - f_dom)))
        out["dominant"] = dict(f=float(f[k]), nu_real=bool(ok[k]), rel_err=float(err[k]))
    return out

def grid_shape_metrics(phi_z, ref: Reference):
    nx, ny = ref.sc.shape
    P = np.asarray(phi_z).reshape(ny, nx)

    k = np.argmax(np.abs(P))
    P = P * np.exp(-1j * np.angle(P.ravel()[k]))
    R = np.real(P)
    tot = np.sum(np.abs(P) ** 2)
    xu = float(np.sum(np.abs(P.sum(1)) ** 2) / (nx * tot)) if tot > 0 else np.nan
    mir = float(np.sum(np.abs(P + P[:, ::-1]) ** 2) / (4 * tot)) if tot > 0 else np.nan
    col = R[:, nx // 2]
    nz = col[np.abs(col) > 1e-6 * np.abs(col).max()]
    sc = int(np.sum(np.diff(np.sign(nz)) != 0))
    return dict(x_uniformity=xu, mirror_even=mir, centre_sign_changes=sc)

def participation(V, z, q0, out_rows, nsteps):
    a = linalg.solve(V, q0)
    Cv = V[out_rows] * a[None, :]
    amp2 = np.sum(np.abs(Cv) ** 2, 0)
    r2 = np.abs(z) ** 2
    geo = np.where(np.abs(1 - r2) > 1e-14, (1 - r2 ** nsteps) / np.where(np.abs(1 - r2) > 1e-14, 1 - r2, 1), nsteps)
    return amp2 * geo, a
