# Modal participation and linear response pipeline
from __future__ import annotations

import time

import numpy as np
from scipy import linalg

from . import linearize as LZ
from .era import era_free
from .mesh import sensors_centre
from .params import Kappa, Material
from .reference import Reference

def linear_model(ref: Reference, x_eq, planar: bool, projector=None, spot_check_cols=0):
    t0 = time.perf_counter()
    dofs = LZ.free_dofs(ref, (2,)) if planar else LZ.free_dofs(ref)
    if ref.drag_on:

        J, _ = LZ.jacobian_state(ref, x_eq, dofs)
        t1 = time.perf_counter()
        z, V = linalg.eig(J)
        t2 = time.perf_counter()
        m = len(dofs)
        return dict(dofs=dofs, nu=None, Phi=V[:m], z=z, V=V, d=None, t_jac=t1 - t0, t_eig=t2 - t1, m=m,
                    jacobian_method="cpu_complex_step_full_state", jacobian_spot_check=None)
    check = None
    if projector is None:
        Jp = LZ.jacobian_projection(ref, x_eq, dofs)
        method = "cpu_complex_step"
    else:
        Jp = projector.jacobian_projection(x_eq, dofs)
        method = "gpu_forward_tangent"
        tj = time.perf_counter()
        if spot_check_cols:
            cols = np.sort(np.random.default_rng(20261014).choice(len(dofs), min(spot_check_cols, len(dofs)),
                                                                  replace=False))
            Jc = LZ.jacobian_projection(ref, x_eq, dofs, cols=cols)
            check = dict(columns=int(len(cols)), rel_max_diff=float(np.abs(Jp[:, cols] - Jc).max() / np.abs(Jc).max()),
                         cpu_seconds=time.perf_counter() - tj)
        t0 += time.perf_counter() - tj
    t1 = time.perf_counter()
    nu, Phi = linalg.eig(Jp)
    t2 = time.perf_counter()
    d = LZ.velocity_factor(ref) if planar else float(np.exp(-ref.damping * ref.h))
    Z = LZ.z_from_nu(nu, d)
    m = len(nu)
    h = ref.h
    z = Z.ravel()

    V = None
    if m <= V_DENSE_MAX:
        Phi2 = np.repeat(Phi, 2, axis=1)
        V = np.vstack([Phi2, Phi2 * ((1 - 1 / z) / h)[None, :]])
    cr = None
    if abs(d - 1.0) == 0.0:
        cr = LZ.cos_rule_summary(LZ.cos_rule(nu, d, h))
    return dict(dofs=dofs, nu=nu, Phi=Phi, z=z, V=V, d=d, h=h, t_jac=t1 - t0, t_eig=t2 - t1, m=m,
                jacobian_method=method, jacobian_spot_check=check, cos_rule=cr)

V_DENSE_MAX = 1500

def modal_coefficients(lin, q0):
    if lin.get("nu") is None:
        return linalg.solve(lin["V"], q0)
    m = lin["m"]
    zz = lin["z"].reshape(m, 2)
    c = (1 - 1 / zz) / lin["h"]
    lu = linalg.lu_factor(lin["Phi"])
    b = linalg.lu_solve(lu, q0[:m].astype(complex))
    u = linalg.lu_solve(lu, q0[m:].astype(complex))
    ap = (u - c[:, 1] * b) / (c[:, 0] - c[:, 1])
    return np.stack([ap, b - ap], 1).ravel()

def mode_rows(lin, rows):
    if lin.get("nu") is None:
        return lin["V"][rows]
    return np.repeat(lin["Phi"][rows], 2, axis=1)

def excitation_velocity(ref: Reference, v0=2e-4, kind="uniform_z"):
    v = np.zeros((ref.sc.n, 3))
    if kind == "uniform_z":
        v[ref.free, 2] = v0
    else:
        raise ValueError(kind)
    return v

def predicted_dominant(lin, ref, v_init, sensor_ids, nframes, nsub, fband=(0.05, 5.0), top=6):
    dofs = lin["dofs"]
    m = len(dofs)
    q0 = np.r_[np.zeros(m), v_init.reshape(-1)[dofs]]

    pos = {int(dd): k for k, dd in enumerate(dofs)}
    rows = np.array([pos[int(3 * s + 2)] for s in sensor_ids])
    a = modal_coefficients(lin, q0)
    amp2 = np.sum(np.abs(mode_rows(lin, rows) * a[None, :]) ** 2, 0)
    r2 = np.abs(lin["z"]) ** 2
    nst = nframes * nsub
    one = np.abs(1 - r2) > 1e-14
    E = amp2 * np.where(one, (1 - r2 ** nst) / np.where(one, 1 - r2, 1), nst)
    s = LZ.s_from_z(lin["z"], ref.h)
    f, zeta = LZ.fz_from_s(s)
    keep = (np.imag(s) > 0) & (f >= fband[0]) & (f <= fband[1])
    idx = np.flatnonzero(keep)
    tot = E[np.imag(s) >= 0].sum()
    order = idx[np.argsort(-E[idx])][:top]
    return [dict(f=float(f[k]), zeta=float(zeta[k]), energy_share=float(E[k] / tot), index=int(k)) for k in order], a

def linear_response(lin, ref, v_init, sensor_ids, nframes, nsub):
    dofs = lin["dofs"]
    m = len(dofs)
    q0 = np.r_[np.zeros(m), v_init.reshape(-1)[dofs]]
    pos = {int(dd): k for k, dd in enumerate(dofs)}
    rows = np.array([pos[int(3 * s + 2)] for s in sensor_ids])
    a = modal_coefficients(lin, q0)
    zf = lin["z"] ** nsub
    k = np.arange(nframes + 1)
    Ca = mode_rows(lin, rows) * a[None, :]
    Y = np.zeros((len(rows), nframes + 1), complex)
    for j0 in range(0, len(zf), 1000):
        Y += Ca[:, j0:j0 + 1000] @ (zf[j0:j0 + 1000, None] ** k[None, :])
    return np.real(Y).T

def match(dominant, clusters, rel=0.05):
    out = []
    for d in dominant:
        if not clusters:
            out.append(dict(d, era_f=None, era_zeta=None, df_rel=None, dzeta_rel=None))
            continue
        c = min(clusters, key=lambda c: abs(c["f"] - d["f"]))
        df = (c["f"] - d["f"]) / d["f"]
        if abs(df) > rel:
            out.append(dict(d, era_f=None, era_zeta=None, df_rel=None, dzeta_rel=None, nearest_era_f=c["f"]))
            continue
        out.append(dict(d, era_f=c["f"], era_zeta=c["z"], era_n_orders=c["n_orders"], df_rel=df,
                        dzeta_rel=(c["z"] - d["zeta"]) / d["zeta"] if d["zeta"] != 0 else None))
    return out
