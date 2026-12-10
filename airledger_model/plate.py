# Hanging-sheet structural mass, tension and bending matrices
import numpy as np
from scipy.linalg import eigh

from .hermite import Mesh1D, uniform_nodes, graded_nodes
from .constants import G

def geigh(K, M, n=None, eigvals_only=False):
    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T)
    s = 1.0 / np.sqrt(np.abs(np.diag(M)))
    Ks = s[:, None] * K * s[None, :]
    Ms = s[:, None] * M * s[None, :]
    N = K.shape[0]
    n = N if n is None else min(n, N)

    mu, Vs = eigh(Ms, Ks, subset_by_index=[N - n, N - 1])
    Vs = Vs[:, ::-1]
    lam = np.einsum("ij,ij->j", Vs, Ks @ Vs) / np.einsum("ij,ij->j", Vs, Ms @ Vs)
    order = np.argsort(lam)
    lam, Vs = lam[order], Vs[:, order]
    if eigvals_only:
        return lam
    V = s[:, None] * Vs
    V = V / np.sqrt(np.einsum("ij,ij->j", V, M @ V))
    return lam, V

class Bending:

    def __init__(self, rx=1.0, nu=0.0, r66=None):
        self.rx = float(rx)
        self.nu = float(nu)
        self.r66 = float(r66) if r66 is not None else 0.5 * (np.sqrt(self.rx) - self.nu * np.sqrt(self.rx))

    def coefficients(self, B):
        return dict(D11=self.rx * B, D22=B, D12=self.nu * np.sqrt(self.rx) * B, D66=self.r66 * B)

def bending_stiffness_from_length(w, c, g=G):
    return w * g * c**3

def default_z_nodes(L, c_min, n_target=40, growth=1.15):
    h_max = L / n_target
    if c_min > 0:
        l_top = np.sqrt(c_min**3 / L)
        h_top = min(h_max, l_top / 2.0)
        h_bot = min(h_max, c_min / 6.0)
    else:
        h_top = h_max / 4.0
        h_bot = h_max / 4.0
    return graded_nodes(L, h_top, h_bot, h_max, growth=growth)

class SheetFE:

    def __init__(self, W, L, x_nodes=None, z_nodes=None, nex=8, clamp_slope=True, c_min=0.01):
        self.W = float(W)
        self.L = float(L)
        if x_nodes is None:
            x_nodes = uniform_nodes(-W / 2, W / 2, nex)
        if z_nodes is None:
            z_nodes = default_z_nodes(L, c_min)
        self.xmesh = Mesh1D(x_nodes)
        self.zmesh = Mesh1D(z_nodes)
        self.X = self.xmesh.matrices()
        Lc = self.L
        self.Z = self.zmesh.matrices(weight=lambda s: Lc - s)
        nz = self.zmesh.ndof
        drop = [0, 1] if clamp_slope else [0]
        keep = np.array([i for i in range(nz) if i not in drop])
        self.Sz = np.eye(nz)[:, keep]
        self.clamp_slope = clamp_slope

    def x_basis(self, kind="full"):
        n = len(self.xmesh.nodes)
        nd = self.xmesh.ndof
        if kind == "full":
            return np.eye(nd)
        if kind == "rigid":
            v = self.x_uniform_vector()
            return (v / np.linalg.norm(v))[:, None]
        xs = self.xmesh.nodes
        if not np.allclose(xs, -xs[::-1], atol=1e-12 * self.W):
            raise ValueError("x mesh must be symmetric about x = 0 for a symmetry-reduced basis")
        cols = []
        for i in range(n // 2 + (n % 2)):
            j = n - 1 - i
            if i < j:
                v = np.zeros(nd); s = np.zeros(nd)
                if kind == "sym":
                    v[2 * i] = 1; v[2 * j] = 1
                    s[2 * i + 1] = 1; s[2 * j + 1] = -1
                else:
                    v[2 * i] = 1; v[2 * j] = -1
                    s[2 * i + 1] = 1; s[2 * j + 1] = 1
                cols += [v / np.sqrt(2), s / np.sqrt(2)]
            else:
                v = np.zeros(nd)
                v[2 * i + (0 if kind == "sym" else 1)] = 1
                cols.append(v)
        return np.array(cols).T

    def x_uniform_vector(self):
        v = np.zeros(self.xmesh.ndof)
        v[0::2] = 1.0
        return v

    def z_basis_fe(self):
        return self.Sz

    def beam_chain_1d(self, c3):
        Sz = self.Sz
        K = Sz.T @ (self.Z["G"] + c3 * self.Z["K"]) @ Sz
        M = Sz.T @ self.Z["M"] @ Sz
        return 0.5 * (K + K.T), 0.5 * (M + M.T)

    def z_modes(self, c3, n):
        K, M = self.beam_chain_1d(c3)
        lam, V = geigh(K, M, n)
        return lam, self.Sz @ V

    def matrices(self, Px, Pz):
        X, Z = self.X, self.Z
        p = lambda A, P: P.T @ A @ P
        Mx, Sx, Kx, Cx = p(X["M"], Px), p(X["S"], Px), p(X["K"], Px), p(X["C"], Px)
        Mz, Sz, Kz, Cz, Gz = p(Z["M"], Pz), p(Z["S"], Pz), p(Z["K"], Pz), p(Z["C"], Pz), p(Z["G"], Pz)
        sym = lambda A: 0.5 * (A + A.T)
        return dict(
            M1=sym(np.kron(Mx, Mz)),
            Kg1=sym(np.kron(Mx, Gz)),
            Kb11=sym(np.kron(Kx, Mz)),
            Kb22=sym(np.kron(Mx, Kz)),
            Kb12=sym(np.kron(Cx, Cz.T) + np.kron(Cx.T, Cz)),
            Kb66=sym(4.0 * np.kron(Sx, Sz)),
        )

    @staticmethod
    def stiffness(mats, w, B, g=G, bending=None, delta=None):
        bending = bending or Bending()
        D = bending.coefficients(B)
        grav = (w if delta is None else delta) * g
        return (grav * mats["Kg1"] + D["D11"] * mats["Kb11"] + D["D22"] * mats["Kb22"]
                + D["D12"] * mats["Kb12"] + D["D66"] * mats["Kb66"])

    def eval_matrix(self, Px, Pz, xp, zp, dx=0, dz=0):
        Ex = self.xmesh.basis_at(xp, dx) @ Px
        Ez = self.zmesh.basis_at(zp, dz) @ Pz
        return np.kron(Ex, Ez)

def chain_frequencies_fe(L, n=3, g=G, ne=40):
    fe = SheetFE(1.0, L, nex=1, z_nodes=uniform_nodes(0, L, ne), clamp_slope=False)
    K, M = fe.beam_chain_1d(0.0)
    lam = geigh(K, M, n, eigvals_only=True)
    return np.sqrt(g * lam) / (2 * np.pi)

def beam_chain_frequencies(L, c, n=3, g=G, z_nodes=None):
    fe = SheetFE(1.0, L, nex=1, z_nodes=z_nodes if z_nodes is not None else default_z_nodes(L, c),
                 clamp_slope=c > 0)
    K, M = fe.beam_chain_1d(c**3)
    lam = geigh(K, M, n, eigvals_only=True)
    return np.sqrt(g * lam) / (2 * np.pi)
