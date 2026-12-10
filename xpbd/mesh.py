# Hanging-sheet mesh and constraint graph construction
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ORIG_PATH = Path(__file__).resolve().parent / "orig" / "gpu_cloth.py"
_ORIG = None

def orig_module():
    global _ORIG
    if _ORIG is None:
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location("gpu_cloth_orig", ORIG_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gpu_cloth_orig"] = mod
        spec.loader.exec_module(mod)
        _ORIG = mod
    return _ORIG

def sheet_grid(W, L, h, pattern="mirror"):
    ncx = max(1, int(round(W / h)))
    if pattern == "mirror" and ncx % 2:
        ncx += 1
    ncy = max(1, int(round(L / h)))
    nx, ny = ncx + 1, ncy + 1
    xs = np.linspace(0.0, W, nx)
    ys = np.linspace(0.0, -L, ny)
    X, Y = np.meshgrid(xs, ys)
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(nx * ny)], 1)
    faces = []
    for j in range(ncy):
        for i in range(ncx):
            a = j * nx + i
            b, c, d = a + 1, a + nx, a + nx + 1
            if pattern == "uniform":
                diag_bc = True
            elif pattern == "mirror":
                diag_bc = i < ncx // 2
            elif pattern == "alternate":
                diag_bc = (i + j) % 2 == 0
            else:
                raise ValueError(pattern)
            if diag_bc:
                faces += [[a, b, c], [b, d, c]]
            else:
                faces += [[a, b, d], [a, d, c]]
    f = np.asarray(faces, np.int32)
    return v.astype(np.float32), f, (nx, ny)

def draped_grid(W, L_front, L_back, h, radius, pattern="mirror"):
    ncx = max(1, int(round(W / h)))
    if pattern == "mirror" and ncx % 2:
        ncx += 1
    nx = ncx + 1
    n_front = max(1, int(round(L_front / h)))
    n_back = max(1, int(round(L_back / h)))
    n_arc = max(2, int(round(np.pi * radius / h)))
    n_arc += n_arc % 2

    yz = []
    tags = []
    for k in range(n_front):
        yz.append((-L_front + k * L_front / n_front, radius)); tags.append(0)
    for k in range(n_arc + 1):
        phi = np.pi * k / n_arc
        yz.append((radius * np.sin(phi), radius * np.cos(phi))); tags.append(1)
    for k in range(1, n_back + 1):
        yz.append((-k * L_back / n_back, -radius)); tags.append(2)
    yz = np.asarray(yz)
    ny = len(yz)
    seg = np.r_[np.full(n_front, L_front / n_front), np.full(n_arc, np.pi * radius / n_arc),
                np.full(n_back, L_back / n_back)]
    t = np.r_[0.0, np.cumsum(seg)]
    xs = np.linspace(0.0, W, nx)
    v = np.zeros((ny * nx, 3))
    flat = np.zeros((ny * nx, 3))
    for j in range(ny):
        v[j * nx:(j + 1) * nx, 0] = xs
        v[j * nx:(j + 1) * nx, 1] = yz[j, 0]
        v[j * nx:(j + 1) * nx, 2] = yz[j, 1]
        flat[j * nx:(j + 1) * nx, 0] = xs
        flat[j * nx:(j + 1) * nx, 1] = -t[j]
    faces = []
    for j in range(ny - 1):
        for i in range(ncx):
            a = j * nx + i
            b, c, d = a + 1, a + nx, a + nx + 1
            diag_bc = {"uniform": True, "mirror": i < ncx // 2, "alternate": (i + j) % 2 == 0}[pattern]
            faces += [[a, b, c], [b, d, c]] if diag_bc else [[a, b, d], [a, d, c]]
    apex_row = n_front + n_arc // 2
    return (v.astype(np.float32), np.asarray(faces, np.int32), (nx, ny), t, apex_row,
            flat.astype(np.float32), np.asarray(tags))

def greedy_colors(items, n_vertices):
    colors, used = [], [set() for _ in range(n_vertices)]
    for it in items:
        c = 0
        while any(c in used[k] for k in it):
            c += 1
        for k in it:
            used[k].add(c)
        colors.append(c)
    return np.asarray(colors, np.int64)

def triangle_vertex_area(v, f):
    tri = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    return np.bincount(f.ravel(), np.repeat(tri / 3, 3), minlength=len(v)).astype(np.float32)

def hinges_from_faces(f):
    emap = {}
    for fi, tri in enumerate(f):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            emap.setdefault(key, []).append(fi)
    out = []
    for (a, b), fl in sorted(emap.items()):
        if len(fl) != 2:
            continue
        o1 = next(int(k) for k in f[fl[0]] if k != a and k != b)
        o2 = next(int(k) for k in f[fl[1]] if k != a and k != b)
        out.append((o1, o2, a, b))
    return np.asarray(out, np.int32).reshape(-1, 4)

@dataclass
class Topology:
    edges: np.ndarray
    kind: np.ndarray
    rest: np.ndarray
    groups: list
    hinges: np.ndarray
    hinge_groups: list
    hinge_rest_len: np.ndarray
    hinge_rest_area: np.ndarray
    area: np.ndarray
    hinge_weight: np.ndarray | None = None

HINGE_WEIGHTS = ("standard", "isotropic")

def diagonal_hinge_mask(v_rest, H, tol=1e-9):
    vr = np.asarray(v_rest, np.float64)
    a = np.abs(vr[H[:, 3]] - vr[H[:, 2]])[:, :2]
    return (a[:, 0] > tol) & (a[:, 1] > tol)

def build_topology(v_rest, f, bend_model="surrogate", hinge_weights="standard"):
    if hinge_weights not in HINGE_WEIGHTS:
        raise ValueError(hinge_weights)
    orig = orig_module()
    edges, kind, length, groups, area = orig.constraints(np.asarray(v_rest, np.float32), np.asarray(f, np.int32))
    empty = np.zeros((0, 4), np.int32)
    if bend_model == "surrogate":
        return Topology(edges, kind, length, groups, empty, [], np.zeros(0), np.zeros(0), area)
    if bend_model not in ("dihedral", "none"):
        raise ValueError(bend_model)
    keep = kind == 0
    e, k, l = edges[keep], kind[keep], length[keep]

    order0 = np.lexsort((e[:, 1], e[:, 0]))
    e, k, l = e[order0], k[order0], l[order0]
    col = greedy_colors([tuple(x) for x in e], len(v_rest))
    order = np.argsort(col, kind="stable")
    e, k, l, col = e[order], k[order], l[order], col[order]
    groups = [np.flatnonzero(col == c).astype(np.int32) for c in range(col.max() + 1)]
    if bend_model == "none":
        return Topology(e, k, l, groups, empty, [], np.zeros(0), np.zeros(0), area)
    H = hinges_from_faces(f)
    hc = greedy_colors([tuple(x) for x in H], len(v_rest))
    order = np.argsort(hc, kind="stable")
    H, hc = H[order], hc[order]
    hgroups = [np.flatnonzero(hc == c).astype(np.int32) for c in range(hc.max() + 1)]
    vr = np.asarray(v_rest, np.float64)
    elen = np.linalg.norm(vr[H[:, 3]] - vr[H[:, 2]], axis=1)
    a1 = np.linalg.norm(np.cross(vr[H[:, 2]] - vr[H[:, 0]], vr[H[:, 3]] - vr[H[:, 0]]), axis=1) / 2
    a2 = np.linalg.norm(np.cross(vr[H[:, 2]] - vr[H[:, 1]], vr[H[:, 3]] - vr[H[:, 1]]), axis=1) / 2
    hw = None
    if hinge_weights == "isotropic":
        hw = np.where(diagonal_hinge_mask(vr, H), 0.5, 1.0)
    return Topology(e, k, l, groups, H, hgroups, elen, a1 + a2, area, hw)

@dataclass
class Scene:
    name: str
    v0: np.ndarray
    v_rest: np.ndarray
    faces: np.ndarray
    pinned: np.ndarray
    topo: Topology
    bend_model: str
    shape: tuple
    W: float
    L: float
    h: float
    copies: int = 1
    collider: dict | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.v0)

    def vid(self, i, j, copy=0):
        nx, ny = self.shape
        return copy * nx * ny + j * nx + i

def _check_weights(pattern, hinge_weights):
    if hinge_weights == "isotropic" and pattern != "alternate":
        raise ValueError("hinge_weights='isotropic' is only direction-independent on the 'alternate' grid")

def hanging_sheet(W=1.118, L=0.781, h=0.05, bend_model="dihedral", pattern="mirror", copies=1, gap=0.5,
                  hinge_weights="standard"):
    _check_weights(pattern, hinge_weights)
    v, f, shape = sheet_grid(W, L, h, pattern)
    pinned = np.zeros(len(v), bool)
    pinned[: shape[0]] = True
    topo = build_topology(v, f, bend_model, hinge_weights)
    sc = Scene("hanging_sheet", v, v.copy(), f, pinned, topo, bend_model, shape, W, L, h,
               meta=dict(pattern=pattern, clamp="top row y = 0", hinge_weights=hinge_weights))
    return tile(sc, copies, gap) if copies > 1 else sc

def draped_sheet(W=1.118, L_front=0.781, L_back=0.55, h=0.05, radius=0.0125, bend_model="dihedral",
                 pattern="mirror", pin="apex", margin=0.0, hinge_weights="standard"):
    _check_weights(pattern, hinge_weights)
    v, f, shape, t, apex, flat, tags = draped_grid(W, L_front, L_back, h, radius, pattern)
    nx, ny = shape
    pinned = np.zeros(len(v), bool)
    if pin == "apex":
        pinned[apex * nx:(apex + 1) * nx] = True
    elif pin == "arc":
        rows = np.flatnonzero(tags == 1)
        for j in rows:
            pinned[j * nx:(j + 1) * nx] = True
    else:
        raise ValueError(pin)
    topo = build_topology(flat, f, bend_model, hinge_weights)
    return Scene("draped_sheet", v, flat, f, pinned, topo, bend_model, shape, W, L_front, h,
                 collider=dict(kind="cylinder_x", y=0.0, z=0.0, radius=radius + margin),
                 meta=dict(pattern=pattern, pin=pin, L_back=L_back, radius=radius, apex_row=int(apex),
                           row_tags=tags.tolist(), row_arclength=t.tolist(), hinge_weights=hinge_weights))

def tile(sc: Scene, copies: int, gap: float):
    n = sc.n
    dx = sc.W + gap
    off = np.arange(copies)
    v0 = np.concatenate([sc.v0 + np.float32(dx * k) * np.float32([1, 0, 0]) for k in off]).astype(np.float32)
    vr = np.concatenate([sc.v_rest + np.float32(dx * k) * np.float32([1, 0, 0]) for k in off]).astype(np.float32)
    faces = np.concatenate([sc.faces + n * k for k in off]).astype(np.int32)
    pinned = np.tile(sc.pinned, copies)
    T = sc.topo
    ne, nh = len(T.edges), len(T.hinges)

    def merge(groups, count):
        new_groups, order, pos = [], [], 0
        for g in groups:
            idx = np.concatenate([g + count * k for k in off])
            order.append(idx)
            new_groups.append(np.arange(pos, pos + len(idx), dtype=np.int32))
            pos += len(idx)
        return (np.concatenate(order) if order else np.zeros(0, np.int64)), new_groups

    eorder, egroups = merge(T.groups, ne)
    edges_all = np.concatenate([T.edges + n * k for k in off])
    kind_all = np.tile(T.kind, copies)
    rest_all = np.tile(T.rest, copies)
    horder, hgroups = merge(T.hinge_groups, nh)
    hw = None
    if nh:
        H_all = np.concatenate([T.hinges + n * k for k in off])[horder]
        hl = np.tile(T.hinge_rest_len, copies)[horder]
        ha = np.tile(T.hinge_rest_area, copies)[horder]
        if T.hinge_weight is not None:
            hw = np.tile(T.hinge_weight, copies)[horder]
    else:
        H_all, hl, ha = T.hinges, T.hinge_rest_len, T.hinge_rest_area
    topo = Topology(edges_all[eorder].astype(np.int32), kind_all[eorder], rest_all[eorder].astype(np.float32),
                    egroups, H_all.astype(np.int32), hgroups, hl, ha, np.tile(T.area, copies), hw)
    out = Scene(sc.name, v0, vr, faces, pinned, topo, sc.bend_model, sc.shape, sc.W, sc.L, sc.h,
                copies=copies, collider=sc.collider, meta=dict(sc.meta, tile_gap=gap))
    return out

def vertex_face_csr(f, n):
    counts = np.bincount(f.ravel(), minlength=n)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    order = np.argsort(f.ravel(), kind="stable")
    faces_of = (order // 3).astype(np.int32)
    return offsets, faces_of

def sensors_centre(sc: Scene, rows=(0.2, 0.4, 0.6, 0.8, 1.0), cols=(0.5, 0.0, 1.0), copy=0):
    nx, ny = sc.shape
    ids = []
    for c in cols:
        i = int(round(c * (nx - 1)))
        for r in rows:
            j = int(round(r * (ny - 1)))
            ids.append(sc.vid(i, j, copy))
    return np.asarray(ids, np.int64)
