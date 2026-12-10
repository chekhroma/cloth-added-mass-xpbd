# Coupled hanging-sheet and potential-flow eigenproblem solver
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, block_diag
from scipy.optimize import brentq

from .constants import G, RHO_AIR
from .plate import SheetFE, Bending, default_z_nodes, geigh
from .hermite import uniform_nodes, symmetric_graded_nodes
from .panel import rect_qvlm, AddedMassOperator, Plane

@dataclass
class SheetSpec:
    W: float
    L: float
    offset: float = 0.0
    x0: float = 0.0

def auto_lattice(W, L, panels_target=1600, n_min_x=8, n_min_z=12):
    r = W / L
    nx = max(n_min_x, int(round(np.sqrt(panels_target * r)))) + 1
    nz = max(n_min_z, int(round(np.sqrt(panels_target / r)))) + 1
    return nx, nz

def auto_nex(Nx, base=8, ratio=2.4):
    n = max(base, int(round((Nx - 1) / ratio)))
    return n + (n % 2)

class HangingSheetModel:

    def __init__(self, sheets, planes=(), image_order=1, lattice=None, panels_target=1600, nex=None, c_min=0.01,
                 n_zmodes=14, bending=None, z_target=40, symmetric="auto", x_edge_ratio=4.0):
        if isinstance(sheets, SheetSpec):
            sheets = [sheets]
        self.sheets = list(sheets)
        self.planes = tuple(planes)
        self.bending = bending or Bending()
        self.n_zmodes = n_zmodes
        self.c_min = c_min
        self.fe, lats = [], []
        for k, s in enumerate(self.sheets):
            Nx, Nz = (lattice[k] if lattice is not None else auto_lattice(s.W, s.L, panels_target))
            ne = nex if nex is not None else auto_nex(Nx)
            fe = SheetFE(s.W, s.L, x_nodes=symmetric_graded_nodes(s.W, ne, x_edge_ratio),
                         z_nodes=default_z_nodes(s.L, c_min, n_target=z_target), clamp_slope=c_min > 0)
            self.fe.append(fe)
            lats.append(rect_qvlm(s.W, s.L, Nx, Nz, x0=s.x0, z0=0.0, n0=s.offset))
        self.lattices = lats
        self.air = AddedMassOperator(lats, self.planes, image_order)
        if symmetric == "auto":
            symmetric = all(abs(s.x0) < 1e-12 for s in self.sheets) and all(p.axis != 0 for p in self.planes)
        self.classes = ("sym", "anti") if symmetric else ("full",)
        self._cache = {}

    def _prepare(self, c, cls, gscale=1.0):
        key = (round(float(c), 12), cls, round(float(gscale), 12))
        if key in self._cache:
            return self._cache[key]
        if c > 0 and self.c_min <= 0:
            raise ValueError("model was built for c = 0 (top slope free); rebuild with c_min > 0")
        if c == 0 and self.c_min > 0:
            raise ValueError("c = 0 requires c_min = 0 (top slope must be free for a chain)")
        bd = self.bending
        Kh, M1, Kg, Kb, Phi, info = [], [], [], [], [], []
        for fe, lat, s in zip(self.fe, self.lattices, self.sheets):
            Px = fe.x_basis(cls)
            lam, Pz = fe.z_modes(c**3 / gscale, self.n_zmodes)
            lam = gscale * lam
            mats = fe.matrices(Px, Pz)
            kb = (bd.rx * mats["Kb11"] + mats["Kb22"] + bd.nu * np.sqrt(bd.rx) * mats["Kb12"]
                  + bd.r66 * mats["Kb66"])
            Kh.append(mats["Kg1"] + c**3 * kb)
            Kg.append(mats["Kg1"]); Kb.append(kb); M1.append(mats["M1"])
            Phi.append(fe.eval_matrix(Px, Pz, lat.xc - s.x0, lat.zc))
            info.append(dict(Px=Px, Pz=Pz, lam=lam, nb=mats["M1"].shape[0]))
        P = block_diag(*Phi)
        out = dict(Kh=block_diag(*Kh), M1=block_diag(*M1), Kg=block_diag(*Kg), Kb=block_diag(*Kb),
                   Ma1=self.air.matrix(P), info=info)
        self._cache[key] = out
        return out

    def vacuum_1d(self, c, n=3, g=G, sheet=0):
        lam = self._prepare(c, self.classes[0])["info"][sheet]["lam"][:n]
        return np.sqrt(g * lam) / (2 * np.pi)

    def solve(self, w, c, rho_air=RHO_AIR, Ca=1.0, g=G, n_per_class=10, classify=True, classes=None):
        modes = []
        for cls in (classes or self.classes):
            d = self._prepare(c, cls)
            K = w * g * d["Kh"]
            M = w * d["M1"] + Ca * rho_air * d["Ma1"]
            n = min(n_per_class, K.shape[0])
            try:
                lam, V = geigh(K, M, n)
            except np.linalg.LinAlgError as err:
                raise ValueError("mass matrix w M + Ca rho M_air not positive definite: the vortex lattice is too "
                                 "coarse for this geometry (e.g. sheet gap << panel size)") from err
            for i in range(n):
                m = dict(f=float(np.sqrt(max(lam[i], 0.0)) / (2 * np.pi)), cls=cls, q=V[:, i])
                if classify:
                    m.update(self.classify(c, cls, V[:, i]))
                modes.append(m)
        modes.sort(key=lambda m: m["f"])
        return modes

    def solve_A1(self, w, delta, c, g=G, n_per_class=10, classify=True, classes=None):
        modes = []
        for cls in (classes or self.classes):
            d = self._prepare(c, cls, gscale=delta / w)
            K = g * (delta * d["Kg"] + w * c**3 * d["Kb"])
            lam, V = geigh(K, w * d["M1"], n_per_class)
            for i in range(len(lam)):
                m = dict(f=float(np.sqrt(max(lam[i], 0.0)) / (2 * np.pi)), cls=cls, q=V[:, i])
                if classify:
                    m.update(self.classify(c, cls, V[:, i], gscale=delta / w))
                modes.append(m)
        modes.sort(key=lambda m: m["f"])
        return modes

    def _grid_eval(self, c, cls, sheet, nxg=41, nzg=81, gscale=1.0):
        key = ("grid", round(float(c), 12), cls, sheet, nxg, nzg, round(float(gscale), 12))
        if key not in self._cache:
            fe, s = self.fe[sheet], self.sheets[sheet]
            info = self._prepare(c, cls, gscale)["info"][sheet]
            xg = np.linspace(-s.W / 2, s.W / 2, nxg)
            zg = np.linspace(0, s.L, nzg)
            self._cache[key] = (xg, zg, fe.eval_matrix(info["Px"], info["Pz"], xg, zg))
        return self._cache[key]

    def mode_field(self, c, cls, q, sheet=0, nxg=41, nzg=81, gscale=1.0):
        info = self._prepare(c, cls, gscale)["info"]
        off = int(np.sum([inf["nb"] for inf in info[:sheet]]))
        nb = info[sheet]["nb"]
        xg, zg, E = self._grid_eval(c, cls, sheet, nxg, nzg, gscale)
        return xg, zg, (E @ q[off:off + nb]).reshape(len(xg), len(zg))

    @staticmethod
    def _sign_changes(p, rel=1e-2):
        p = np.asarray(p)
        thr = rel * np.max(np.abs(p)) if np.max(np.abs(p)) > 0 else 0
        s = np.sign(p[np.abs(p) > thr])
        return int(np.sum(s[1:] != s[:-1]))

    def classify(self, c, cls, q, gscale=1.0):
        xg, zg, U = self.mode_field(c, cls, q, 0, gscale=gscale)
        rms = np.sqrt(np.mean(U**2))
        ubar = U.mean(axis=0)
        frac_uniform = float(np.sum(ubar**2) * U.shape[0] / max(np.sum(U**2), 1e-300))
        zstar = int(np.argmax(np.sqrt(np.mean(U**2, axis=0))))
        prof = U[:, zstar]
        nxn = self._sign_changes(prof, 1e-3)
        sym_part = 0.5 * (U + U[::-1, :])
        sym_frac = float(np.sum(sym_part**2) / max(np.sum(U**2), 1e-300))
        if sym_frac > 0.5:
            zprof = ubar if np.max(np.abs(ubar)) > 1e-3 * np.max(np.abs(U)) else U[U.shape[0] // 2]
        else:
            zprof = (xg[:, None] * U).mean(axis=0)
        nzn = self._sign_changes(zprof, 1e-2)
        xl = (xg[:, None] * U).sum(axis=0)
        frac_linear = float(np.sum(xl**2) / np.sum(xg**2) / max(np.sum(U**2), 1e-300))

        if sym_frac > 0.5 and frac_uniform >= 0.5:
            fam = "sway"
        elif sym_frac <= 0.5 and frac_linear >= 0.5:
            fam = "twist"
        elif sym_frac > 0.5:
            fam = f"sym_x{nxn}"
        else:
            fam = f"anti_x{nxn}"
        mid = U.shape[0] // 2
        edge_center = float(0.5 * (prof[0] + prof[-1]) / prof[mid]) if abs(prof[mid]) > 1e-12 * np.max(np.abs(prof)) else float("nan")
        out = dict(label=f"{fam}{nzn + 1}", family=fam, n=nzn + 1, x_nodes=nxn, frac_x_uniform=frac_uniform,
                   frac_x_linear=frac_linear, sym_frac=sym_frac, edge_over_center=edge_center,
                   z_of_max=float(zg[zstar]))
        if len(self.sheets) > 1:
            amps, corr = [], []
            for k in range(1, len(self.sheets)):
                _, zk, Uk = self.mode_field(c, cls, q, k, gscale=gscale)
                amps.append(float(np.sqrt(np.mean(Uk**2)) / max(rms, 1e-300)))
                zz = zk[zk <= min(zk[-1], zg[-1])]
                a0 = np.array([np.interp(zz, zg, U[i]) for i in range(U.shape[0])]) if U.shape[0] == Uk.shape[0] else None
                ak = np.array([np.interp(zz, zk, Uk[i]) for i in range(Uk.shape[0])])
                corr.append(float(np.sum(a0 * ak) / np.sqrt(max(np.sum(a0**2) * np.sum(ak**2), 1e-300))))
            ph = "in" if corr[0] > 0.5 else ("anti" if corr[0] < -0.5 else "mixed")
            out.update(other_sheet_rms_ratio=amps, other_sheet_correlation=corr, phase=ph,
                       label=out["label"] + "_" + ph)
        return out

    def sway(self, modes, nmax=3, phase=None):
        out = {}
        for m in modes:
            if phase is not None and m.get("phase") != phase:
                continue
            if m["family"] == "sway" and m["n"] <= nmax and f"sway{m['n']}" not in out:
                out[f"sway{m['n']}"] = m
            if m["family"] == "twist" and "twist1" not in out and m["n"] == 1:
                out["twist1"] = m

        for k, m in out.items():
            if k.startswith("sway"):
                gaps = [abs(o["f"] / m["f"] - 1) for o in modes if o is not m and o["cls"] == m["cls"]
                        and o["family"] != "sway" and o.get("phase") == m.get("phase")]
                m["near_mode_gap"] = float(min(gaps)) if gaps else float("inf")
        return out

    def rayleigh(self, w, c, rho_air=RHO_AIR, Ca=1.0, g=G, n=3, sheet=0):
        cls = "sym" if "sym" in self.classes else "full"
        d = self._prepare(c, cls)
        info = d["info"]
        fe = self.fe[sheet]
        ax = np.linalg.lstsq(info[sheet]["Px"], fe.x_uniform_vector(), rcond=None)[0]
        off = int(np.sum([inf["nb"] for inf in info[:sheet]]))
        nzm = info[sheet]["Pz"].shape[1]
        fvac = np.sqrt(g * info[sheet]["lam"]) / (2 * np.pi)
        res = []
        for k in range(min(n, nzm)):
            ez = np.zeros(nzm); ez[k] = 1.0
            q = np.zeros(d["M1"].shape[0])
            q[off:off + info[sheet]["nb"]] = np.kron(ax, ez)
            mu = rho_air * float(q @ d["Ma1"] @ q) / float(q @ d["M1"] @ q)
            res.append(dict(n=k + 1, mu=mu, f_vac=float(fvac[k]), f=float(fvac[k] * np.sqrt(w / (w + Ca * mu)))))
        return res

    def strip(self, w, c, rho_air=RHO_AIR, Ca=1.0, g=G, n=3, sheet=0):
        W = self.sheets[sheet].W
        mu = rho_air * np.pi * W / 4
        fv = self.vacuum_1d(c, n, g, sheet)
        return [dict(n=k + 1, mu=mu, f_vac=float(fv[k]), f=float(fv[k] * np.sqrt(w / (w + Ca * mu)))) for k in range(n)]

    def a1_frequencies_1d(self, w, delta, c, g=G, n=3, sheet=0):
        fe = self.fe[sheet]
        Sz = fe.Sz
        K = Sz.T @ ((delta / w) * fe.Z["G"] + c**3 * fe.Z["K"]) @ Sz
        M = Sz.T @ fe.Z["M"] @ Sz
        lam = geigh(K, M, n, eigvals_only=True)
        return np.sqrt(g * lam) / (2 * np.pi)

    def a1_matched_delta(self, w, c, f1_target, g=G, sheet=0):
        fun = lambda r: self.a1_frequencies_1d(w, r * w, c, g, 1, sheet)[0] - f1_target
        lo, hi = 1e-6, 1.0
        if fun(hi) < 0:
            return float("nan")
        if fun(lo) > 0:
            return float("nan")
        return brentq(fun, lo, hi, xtol=1e-12) * w

COLTRARO_DELTA_REP_I = dict(d0=-0.0223, d1=-0.0178, d2=0.0714, d3=0.7664)
COLTRARO_A3_AREA = 0.297 * 0.420

def coltraro_delta_hat(w, area, V=0.0, coeffs=COLTRARO_DELTA_REP_I):
    S = area / COLTRARO_A3_AREA
    d = coeffs["d0"] + coeffs["d1"] * S + coeffs["d2"] * V + coeffs["d3"] * w
    in_range = (0.99 <= S <= 2.01) and (V > 0)
    return d, in_range
