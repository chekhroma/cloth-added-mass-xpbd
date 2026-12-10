# Linearised float64 XPBD observation operator with pinhole camera projection
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import linalg, signal

from . import air
from . import linearize as LZ
from .mesh import hanging_sheet
from .params import Kappa, Material
from .reference import Reference

PKG = Path(__file__).resolve().parent
PROJECT = PKG.parent
SETTINGS_PATH = PKG / "partb_settings.json"
H1_LOCK = PROJECT / "stage0" / "H1" / "lock" / "lock.json"
H1_SETTINGS = PROJECT / "stage0" / "H1" / "lock" / "h1_settings.json"
G02B_LIB = PROJECT / "video" / "spectral_and_ssi.py"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()

def load_settings():
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

def grid(spec):
    if isinstance(spec, dict) and "geomspace" in spec:
        a, b, n = spec["geomspace"]
        return np.geomspace(a, b, int(n))
    return np.asarray(spec, float)

def kappa_of(d):
    return Kappa(float(d["dt"]), int(d["substeps"]), int(d["iterations"]))

def locked_outcome_settings(verify=True):
    if verify:
        lock = json.loads(H1_LOCK.read_text(encoding="utf-8"))
        want = lock["sha256"]["h1_settings.json"].upper()
        got = sha256_file(H1_SETTINGS)
        if got != want:
            raise RuntimeError(f"h1_settings.json hash {got} != lock {want}")
    S = json.loads(H1_SETTINGS.read_text(encoding="utf-8"))
    return S["outcome"]["canon"], S["outcome"]["robust"]

def outcome_stats(f, P, C, O):
    f = np.asarray(f, float)
    P = np.asarray(P, float)
    b = (f > C["band"][0]) & (f <= C["band"][1])
    fb = (f >= C["floor_band"][0]) & (f <= C["floor_band"][1])
    fl = float(np.median(P[fb]))
    Ps = np.maximum(P - fl, 0)
    raw = float(np.sum(f[b] * P[b]) / np.sum(P[b]))
    sub = float(np.sum(f[b] * Ps[b]) / np.sum(Ps[b])) if np.sum(Ps[b]) > 0 else np.nan
    share = float(fl * b.sum() / np.sum(P[b]))
    fbo = (f >= O["floor_band"][0]) & (f <= O["floor_band"][1])
    flo = float(np.median(P[fbo]))
    Pso = np.maximum(P - flo, 0)
    b2 = (f >= O["centroid2_band"][0]) & (f <= O["centroid2_band"][1])
    c2 = float(np.sum(f[b2] * Pso[b2]) / np.sum(Pso[b2])) if np.sum(Pso[b2]) > 0 else np.nan
    pb = (f >= O["peak_band"][0]) & (f <= O["peak_band"][1])
    sm = np.convolve(Pso, np.ones(O["peak_smooth_bins"]) / O["peak_smooth_bins"], "same")
    i = np.flatnonzero(pb)[int(np.argmax(sm[pb]))]
    pk = float(f[i])
    if 0 < i < len(f) - 1:
        y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            pk = float(f[i] + 0.5 * (y0 - y2) / den * (f[1] - f[0]))
    return dict(centroid_floor_subtracted=sub, centroid_raw=raw, floor=fl, floor_share_0_5=share,
                centroid_0p25_2=c2, peak_hz=pk)

class PeriodogramKernel:

    def __init__(self, fs, nperseg):
        N = int(nperseg)
        self.fs, self.N = float(fs), N
        w = signal.get_window("hann", N)
        n = np.arange(N)
        X = np.c_[np.ones(N), n]
        D = np.eye(N) - X @ np.linalg.solve(X.T @ X, X.T)
        self.f = np.fft.rfftfreq(N, 1 / fs)
        K = len(self.f)
        E = np.exp(-2j * np.pi * np.outer(np.arange(K), n) / N)
        A = (E * w[None, :]) @ D

        F = np.fft.fft(A, 2 * N, axis=1)
        ac = np.fft.ifft(np.abs(F) ** 2, axis=1)[:, :N]
        self.c = ac
        self.scale = 2.0 / (fs * np.sum(w ** 2))
        self.lags = np.arange(N) / fs

    def expected(self, r):
        r = np.asarray(r, float)
        E = r[0] * np.real(self.c[:, 0]) + 2.0 * np.real(self.c[:, 1:] @ r[1:])
        return self.scale * E

def camera_frame(W, L, cam):
    C = np.array([W / 2 + cam["lateral_offset_m"], -L / 2, cam["distance_m"]])
    O = np.array([W / 2, -L / 2, 0.0])
    ew = (O - C) / np.linalg.norm(O - C)
    eu = np.cross(np.array([0.0, 1.0, 0.0]), ew)
    eu /= np.linalg.norm(eu)
    ev = np.cross(ew, eu)
    return C, eu, ev, ew

def channel_gains(points, W, L, cam):
    C, eu, ev, ew = camera_frame(W, L, cam)
    r = np.asarray(points, float) - C[None, :]
    rw = r @ ew

    def duv(d):
        du = (d @ eu * rw - (r @ eu) * (d @ ew)) / rw ** 2
        dv = (d @ ev * rw - (r @ ev) * (d @ ew)) / rw ** 2
        return du, dv
    duz, dvz = duv(np.array([0.0, 0.0, 1.0]))
    dux, dvx = duv(np.array([1.0, 0.0, 0.0]))
    duy, dvy = duv(np.array([0.0, 1.0, 0.0]))
    return duz ** 2 + dvz ** 2, np.abs(dux * dvy - duy * dvx)

def mu_scalar(w, L, c):
    tab = air.load_table()
    Ls = sorted({k[0] for k in tab})
    cs = sorted({k[1] for k in tab})
    cc = float(np.clip(c, cs[0], cs[-1]))
    Lc = float(np.clip(L, Ls[0], Ls[-1]))

    def at(Ln, cn):
        rows = tab[(Ln, cn)]
        ws = np.array([r["w"] for r in rows])
        mus = np.array([r["mu1_eff_full"] for r in rows])
        ok = np.isfinite(mus)
        return float(np.interp(w, ws[ok], mus[ok]))
    i = int(np.clip(np.searchsorted(Ls, Lc) - 1, 0, len(Ls) - 2))
    j = int(np.clip(np.searchsorted(cs, cc) - 1, 0, len(cs) - 2))
    tL = (Lc - Ls[i]) / (Ls[i + 1] - Ls[i])
    tc = (np.log(cc) - np.log(cs[j])) / (np.log(cs[j + 1]) - np.log(cs[j]))
    v = ((1 - tL) * (1 - tc) * at(Ls[i], cs[j]) + tL * (1 - tc) * at(Ls[i + 1], cs[j])
         + (1 - tL) * tc * at(Ls[i], cs[j + 1]) + tL * tc * at(Ls[i + 1], cs[j + 1]))
    return float(v)

def w_from_s(s, L, c, iters=60):
    if s >= 1:
        return np.inf
    w = 0.2
    for _ in range(iters):
        w_new = mu_scalar(w, L, c) * s / (1 - s)
        if abs(w_new - w) < 1e-12:
            break
        w = w_new
    return float(w)

def s_from_w(w, L, c):
    mu = mu_scalar(w, L, c)
    return w / (w + mu), mu

EQ_TOL = 1e-9

def scene(edge, L, S=None):
    S = S or load_settings()
    sh = S["sheet"]
    return hanging_sheet(W=sh["W"], L=L, h=edge, bend_model=sh["bend_model"], pattern=sh["pattern"],
                         hinge_weights=sh["hinge_weights"])

def linearise(sc, kap, mat, x0=None):
    from . import gpu_lin as GL
    t0 = time.perf_counter()
    ref = Reference(sc, kap, mat)
    proj = GL.GPUProjector(ref)

    def ok(xx, lg):
        return LZ.is_planar_z(xx, ref) and lg["residual"] <= 100 * EQ_TOL

    tries = []
    starts = ([("warm", x0)] if x0 is not None else []) + [("flat", sc.v0)]
    xe = log = None
    for name, xs in starts:
        xa, la = GL.equilibrium_gpu(ref, x0=np.asarray(xs, np.float64), tol=EQ_TOL, max_iter=200000, proj=proj)
        tries.append(dict(start=name, residual=la["residual"], planar=LZ.is_planar_z(xa, ref),
                          iterations=la["iterations"]))
        if ok(xa, la):
            xe, log = xa, dict(la, start=name)
            break
    if xe is None:

        from .solver import XPBDSolver
        sw = XPBDSolver(sc, kap, mat)
        sw.settle(substeps=20000, chunk=500)
        xw = sw.state()[0].astype(np.float64)
        del sw
        xn, ln = GL.equilibrium_newton_gpu(ref, xw, planar=True, proj=proj, tol=EQ_TOL)
        xa, la = GL.equilibrium_gpu(ref, x0=xn, tol=EQ_TOL, max_iter=200000, proj=proj)
        tries.append(dict(start="warp_settle_newton", residual=la["residual"], planar=LZ.is_planar_z(xa, ref),
                          newton_residual=ln["residual"]))
        xe, log = xa, dict(la, start="warp_settle_newton")
    log["tries"] = tries
    if not LZ.is_planar_z(xe, ref):
        raise RuntimeError(f"no planar equilibrium found: {tries}")
    dofs = LZ.free_dofs(ref, (2,))
    t1 = time.perf_counter()
    J = proj.jacobian_projection(xe, dofs)
    t2 = time.perf_counter()
    nu, Phi = linalg.eig(J)
    Pinv = linalg.inv(Phi)
    t3 = time.perf_counter()
    d = LZ.velocity_factor(ref)
    cr = LZ.cos_rule_summary(LZ.cos_rule(nu, d, ref.h)) if d == 1.0 else None
    return dict(nu=nu, Phi=Phi, Pinv=Pinv, dofs=dofs, verts=dofs // 3, h=ref.h, d=d, x_eq=xe, ref=ref,
                eq=dict(residual=log["residual"], iterations=log.get("iterations"), method=log.get("method"),
                        start=log.get("start"), tries=log.get("tries")),
                stretch_bottom=float(-xe[:, 1].min() / sc.L - 1), cos_rule=cr,
                seconds=dict(equilibrium=t1 - t0, jacobian=t2 - t1, eig=t3 - t2))

def _forcing_cov(kind, area, wt):
    if kind == "white_uncorrelated":
        return np.diag(1.0 / (area * wt ** 2))
    if kind == "white_uniform":
        u = 1.0 / wt
        return np.outer(u, u)
    raise ValueError(kind)

def _beta(B, cvec, kidx, W_fn, chunk=512):
    n = len(cvec)
    out = np.zeros(n, complex)
    Bk = B[:, kidx]
    cc = np.conj(cvec)
    for a in range(0, n, chunk):
        J = np.arange(a, min(n, a + chunk))
        M = Bk[kidx[J]] * cc[None, :] * W_fn(J)
        out[J] = cvec[J] * M.sum(1)
    return out

def damp_roots(z, h, zeta0, nu, d):
    s = np.log(z.astype(complex)) / h
    osc = np.abs(np.imag(s)) > 0
    w0 = np.abs(s)
    s2 = np.where(osc, w0 * (-zeta0 + 1j * np.sign(np.imag(s)) * np.sqrt(1 - zeta0 ** 2)), s)
    z2 = np.exp(s2 * h)
    return z2

def xpbd_pole_model(lin, sc, mat, gains, forcing, damping=None, f_cut=30.0):
    nu, Phi, verts, h, d = lin["nu"], lin["Phi"], lin["verts"], lin["h"], lin["d"]
    Z = LZ.z_from_nu(nu, d)
    S2 = np.log(Z.astype(complex)) / h
    fk = np.min(np.abs(S2), axis=1) / (2 * np.pi)
    keep = np.flatnonzero(fk <= f_cut)
    n1 = sc.shape[0] * sc.shape[1]
    A = np.asarray(sc.topo.area[:n1], np.float64)[verts]
    mu_tot = mat.mu_total(n1)[verts]
    wt = mat.w + mu_tot
    Phik = Phi[:, keep]
    Pinv = (lin["Pinv"] if "Pinv" in lin else linalg.inv(Phi))[keep]
    g2, wimg = gains[0][verts], gains[1][verts]
    wch = wimg * A
    Rm = (Phik.conj().T * (wch * g2 / 2.0)[None, :]) @ Phik / wch.sum()
    Sig = _forcing_cov(forcing, A, wt)
    Q = Pinv @ Sig @ Pinv.conj().T
    Zk = Z[keep]
    nuk = nu[keep]
    if damping is not None and damping.get("zeta_const") is not None:
        z0 = damping["zeta_const"]
        Zn = damp_roots(Zk.ravel(), h, z0, None, d).reshape(-1, 2)
        kap = (1 - Zn[:, 0]) * (1 - Zn[:, 1]) / ((1 - Zk[:, 0]) * (1 - Zk[:, 1]))
        Zk = Zn
    else:
        kap = np.ones(len(keep))
    dz = Zk[:, 0] - Zk[:, 1]
    cpl = h * h * nuk * kap / np.where(np.abs(dz) > 0, dz, 1e-300)
    cvec = np.stack([cpl, -cpl], 1).ravel()
    zvec = Zk.ravel()
    kidx = np.repeat(np.arange(len(keep)), 2)
    B = Rm.T * Q
    beta = _beta(B, cvec, kidx, lambda J: 1.0 / (1.0 - zvec[J][:, None] * np.conj(zvec)[None, :]))
    s = np.log(zvec.astype(complex)) / h
    return dict(s=s, beta=beta, n_modes=int(len(keep)), n_modes_total=int(len(nu)), f_cut=f_cut, kind="xpbd")

def model_modal_pole_model(w, c, L, gains_fn, forcing, h_ref, damping=None, n_per_class=40, f_max=12.0, grid_h=0.0125):
    from . import air_field as AF
    AF._model()
    from airledger_model import HangingSheetModel, SheetSpec
    S = load_settings()
    W = S["sheet"]["W"]
    m = HangingSheetModel(SheetSpec(W, L), c_min=0.01, panels_target=1600)
    modes = m.solve(w, c, rho_air=S["air"]["rho_air"], n_per_class=n_per_class, classify=False)
    modes = [q for q in modes if q["f"] <= f_max]
    nxg = int(round(W / grid_h)) + 1
    nzg = int(round(L / grid_h)) + 1
    xg = np.linspace(-W / 2, W / 2, nxg)
    zg = np.linspace(0, L, nzg)
    U = []
    for q in modes:
        info = m._prepare(c, q["cls"])["info"][0]
        E = m.fe[0].eval_matrix(info["Px"], info["Pz"], xg, zg)
        U.append(E @ q["q"])
    U = np.asarray(U).T
    X, Zm = np.meshgrid(xg, zg, indexing="ij")
    pts = np.c_[X.ravel() + W / 2, -Zm.ravel(), np.zeros(X.size)]
    wx = np.full(nxg, xg[1] - xg[0]); wx[[0, -1]] /= 2
    wz = np.full(nzg, zg[1] - zg[0]); wz[[0, -1]] /= 2
    dA = np.outer(wx, wz).ravel()
    g2, wimg = gains_fn(pts)
    wch = wimg * dA
    Rm = (U.T * (wch * g2 / 2.0)[None, :]) @ U / wch.sum()
    if forcing == "white_uncorrelated":
        Q = (U.T * dA[None, :]) @ U
    elif forcing == "white_uniform":
        gam = U.T @ dA
        Q = np.outer(gam, gam)
    else:
        raise ValueError(forcing)
    fk = np.array([q["f"] for q in modes])
    om = 2 * np.pi * fk
    if damping is not None and damping.get("zeta_const") is not None:
        zk = np.full(len(fk), damping["zeta_const"])
    else:
        zk = LZ.zeta_cos_rule(om * h_ref)
    wd = om * np.sqrt(1 - zk ** 2)
    sp = -zk * om + 1j * wd
    s = np.stack([sp, np.conj(sp)], 1).ravel()
    cvec = np.stack([1 / (2j * wd), -1 / (2j * wd)], 1).ravel()
    kidx = np.repeat(np.arange(len(fk)), 2)
    B = Rm.T * Q
    beta = _beta(B, cvec, kidx, lambda J: -1.0 / (s[J][:, None] + np.conj(s)[None, :]))
    return dict(s=s, beta=beta, n_modes=int(len(fk)), f_modes=fk, zeta_modes=zk, kind="model_modal",
                f_max=f_max)

def colour_weight(f, colour, S=None):
    S = S or load_settings()
    if colour in (None, "white"):
        return np.ones_like(f)
    p = S["forcing"]["colour_sensitivity"][colour]
    if colour == "pink":
        return 1.0 / np.maximum(f, p["f_lo"])
    if colour == "red":
        return 1.0 / (f ** 2 + p["f_c"] ** 2)
    raise ValueError(colour)

def autocov(pm, lags, colour=None, S=None):
    s, beta = pm["s"], pm["beta"]
    if colour not in (None, "white"):
        fj = np.where(np.abs(np.imag(s)) > 0, np.abs(np.imag(s)), np.abs(s)) / (2 * np.pi)
        beta = beta * colour_weight(fj, colour, S)
    r = np.exp(np.outer(lags, s)) @ beta
    return np.real(r), float(np.max(np.abs(np.imag(r))) / max(np.max(np.abs(np.real(r))), 1e-300))

def pole_shares(pm, fband=(0.2, 2.0), top=5):
    s, beta = pm["s"], pm["beta"]
    f = np.abs(np.imag(s)) / (2 * np.pi)
    zeta = -np.real(s) / np.abs(s)
    sel = np.flatnonzero((np.imag(s) > 0) & (f >= fband[0]) & (f <= fband[1]))
    tot = np.sum(np.abs(beta[np.imag(s) > 0]))
    order = sel[np.argsort(-np.abs(beta[sel]))][:top]
    return [dict(f=float(np.abs(s[j]) / (2 * np.pi)), f_d=float(f[j]), zeta=float(zeta[j]),
                 share=float(np.abs(beta[j]) / tot)) for j in order]

def lowest_significant_pole(pm, share_min=0.05, fband=(0.05, 3.0)):
    s, beta = pm["s"], pm["beta"]
    f = np.abs(np.imag(s)) / (2 * np.pi)
    osc = np.imag(s) > 0
    tot = np.sum(np.abs(beta[osc]))
    sel = np.flatnonzero(osc & (f >= fband[0]) & (f <= fband[1]) & (np.abs(beta) / tot >= share_min))
    if not len(sel):
        return dict(f=float("nan"), zeta=float("nan"), share=float("nan"))
    j = sel[np.argmin(f[sel])]
    return dict(f=float(np.abs(s[j]) / (2 * np.pi)), f_d=float(f[j]), zeta=float(-np.real(s[j]) / np.abs(s[j])),
                share=float(np.abs(beta[j]) / tot), share_min=share_min)

class Operator:

    def __init__(self, verify_lock=True, camera="canon"):
        self.S = load_settings()
        self.camera = camera
        Cc, self.O = locked_outcome_settings(verify_lock)
        if camera == "canon":
            self.C, self.cam = Cc, self.S["camera"]
        elif camera == "pg":
            self.C = json.loads(H1_SETTINGS.read_text(encoding="utf-8"))["outcome"]["pg"]
            self.cam = self.S["camera_pg"]
        else:
            raise ValueError(camera)
        self.kern = PeriodogramKernel(self.cam["fs"], self.C["nperseg"])

    def gains_for(self, sc):
        n1 = sc.shape[0] * sc.shape[1]
        return channel_gains(np.asarray(sc.v_rest[:n1], np.float64), sc.W, sc.L, self.cam)

    def outcomes(self, pm, colour=None):
        r, imag_rel = autocov(pm, self.kern.lags, colour, self.S)
        P = self.kern.expected(r)
        out = outcome_stats(self.kern.f, P, self.C, self.O)
        out["autocov_imag_rel"] = imag_rel
        return out, P

    def xpbd_case(self, kap_d, L, mat_kind, s=None, w=None, c=None, x0=None, sc_cache=None, field_cache=None,
                  other=None):
        S = self.S
        c = S["sheet"]["c_primary"] if c is None else c
        edge = kap_d["edge"]
        key = (edge, round(L, 6))
        sc = (sc_cache or {}).get(key) or scene(edge, L, S)
        if sc_cache is not None:
            sc_cache[key] = sc
        kap = kappa_of(kap_d)
        if mat_kind == "scalar":

            wv = w_from_s(s, L, c) if s < 1 else 0.2
            mat = Material(w=wv, mu=wv * (1 - s) / s, c=c, tension_only=S["sheet"]["tension_only"])
        elif mat_kind == "vacuum":
            mat = Material(w=1.0, mu=0.0, c=c, tension_only=S["sheet"]["tension_only"])
        elif mat_kind == "field_sway1":
            from . import air_field as AF
            fk = (edge, round(L, 6))
            if field_cache is not None and fk in field_cache:
                fld, meta = field_cache[fk]
            else:
                fld, meta = AF.vertex_field(sc, "sway1")
                if field_cache is not None:
                    field_cache[fk] = (fld, meta)
            mat = Material(w=w, mu=0.0, c=c, tension_only=S["sheet"]["tension_only"], mu_field=fld,
                           mu_field_label="sway1")
        else:
            raise ValueError(mat_kind)
        lin = linearise(sc, kap, mat, x0=x0)
        gains = self.gains_for(sc)
        res = dict(kappa=kap_d, L=L, c=c, air=mat_kind, s=s, w=w if w is not None else mat.w, mu=mat.mu,
                   eq=lin["eq"], stretch_bottom=lin["stretch_bottom"],
                   cos_rule=lin["cos_rule"], seconds=lin["seconds"], outcomes={})
        t0 = time.perf_counter()
        for forcing in ("white_uncorrelated", "white_uniform"):
            for dname, damp in (("xpbd", None), ("zeta_const", S["damping"]["sensitivity"])):
                if forcing == "white_uniform" and dname != "xpbd":
                    continue
                pm = xpbd_pole_model(lin, sc, mat, gains, forcing, damp)
                for colour in ("white", "pink", "red"):
                    if (forcing != "white_uncorrelated" or dname != "xpbd") and colour != "white":
                        continue
                    o, _ = self.outcomes(pm, colour)
                    res["outcomes"][f"{forcing}|{dname}|{colour}"] = o
                if forcing == "white_uncorrelated" and dname == "xpbd":
                    res["poles_top"] = pole_shares(pm)
                    res["f1_pole"] = lowest_significant_pole(pm)
                    res["n_modes"] = pm["n_modes"]
        if other is not None:
            pm = xpbd_pole_model(lin, sc, mat, other.gains_for(sc), "white_uncorrelated", None)
            res["outcomes_" + other.camera] = {"white_uncorrelated|xpbd|white": other.outcomes(pm)[0]}
        res["seconds"]["operator"] = time.perf_counter() - t0
        return res, lin["x_eq"]

    def model_modal_case(self, w, L, c=None, other=None):
        S = self.S
        c = S["sheet"]["c_primary"] if c is None else c
        kr = S["kappa_ref"]
        h_ref = kr["dt"] / kr["substeps"]
        W = S["sheet"]["W"]
        gfn = lambda pts: channel_gains(pts, W, L, self.cam)
        res = dict(air="model_modal", w=w, L=L, c=c, outcomes={})
        for forcing in ("white_uncorrelated", "white_uniform"):
            for dname, damp in (("xpbd", None), ("zeta_const", S["damping"]["sensitivity"])):
                if forcing == "white_uniform" and dname != "xpbd":
                    continue
                pm = model_modal_pole_model(w, c, L, gfn, forcing, h_ref, damp)
                for colour in ("white", "pink", "red"):
                    if (forcing != "white_uncorrelated" or dname != "xpbd") and colour != "white":
                        continue
                    o, _ = self.outcomes(pm, colour)
                    res["outcomes"][f"{forcing}|{dname}|{colour}"] = o
                if forcing == "white_uncorrelated" and dname == "xpbd":
                    res["poles_top"] = pole_shares(pm)
                    res["f1_pole"] = lowest_significant_pole(pm)
                    res["n_modes"] = pm["n_modes"]
        if other is not None:
            go = lambda pts: channel_gains(pts, W, L, other.cam)
            pm = model_modal_pole_model(w, c, L, go, "white_uncorrelated", h_ref, None)
            res["outcomes_" + other.camera] = {"white_uncorrelated|xpbd|white": other.outcomes(pm)[0]}
        return res

def interp_monotone(xg, yg, x):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(xg, yg, extrapolate=False)(x)

def invert_level(s_grid, c_pred, c_target):
    ls, lc = np.log(np.asarray(s_grid)), np.log(np.asarray(c_pred))
    if not (np.all(np.diff(lc) > 0) or np.all(np.diff(lc) < 0)):
        return None
    t = np.log(c_target)
    if not (min(lc) <= t <= max(lc)):
        return None
    order = np.argsort(lc)
    from scipy.interpolate import PchipInterpolator
    return float(np.exp(PchipInterpolator(lc[order], ls[order])(t)))
