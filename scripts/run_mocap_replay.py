# XPBD replay of free-hanging cloth motion-capture recordings
import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WT = {"polyester": 0.1042, "wool": 0.1804, "cotton": 0.3046, "denim": 0.3046}
GEO = {"A2": (0.594, 0.42, 4, 5), "A3": (0.42, 0.297, 3, 4)}
COL = {"hanger": (-0.0223, -0.0178, 0.0714, 0.7664), "hands": (-0.0359, -0.0117, 0.0780, 0.7890)}

def load_grid(zf, name, size):
    rows = list(csv.reader(io.StringIO(zf.read("tracking_dataset/Free-hanging/" + name).decode("utf-8-sig"))))
    k = next(i for i, r in enumerate(rows) if len(r) > 2 and r[0] == "Frame" and r[1].startswith("Time"))
    nc = len(rows[k])
    A = np.array([[float(v) if v else np.nan for v in (r + [""] * nc)[:nc]] for r in rows[k + 1:] if r and r[0]])
    X = A[:, 2:]
    X = X[:, :3 * (X.shape[1] // 3)].reshape(len(A), -1, 3)
    dt = float(np.median(np.diff(A[:, 1])))
    W, L, nr, ncol = GEO[size]
    with np.errstate(all="ignore"):
        m = np.nanmean(X[:60], 0)
    ok = np.isfinite(m[:, 0]) & (np.isfinite(X[:, :, 0]).mean(0) > 0.5)
    ids = np.where(ok)[0]
    m = m[ok]
    e1 = np.linalg.svd(m[:, [0, 2]] - m[:, [0, 2]].mean(0))[2][0]
    n = np.array([-e1[1], e1[0]])
    c = m.mean(0)
    u, v = (m[:, [0, 2]] - c[[0, 2]]) @ e1, m[:, 1]
    x0 = 0.5 * (u.max() + u.min())
    gx = x0 + np.linspace(-0.5, 0.5, ncol) * np.ptp(u)
    gy = v.max() - np.linspace(0, 1, nr) * np.ptp(v)
    G = np.array([(a, b) for b in gy for a in gx])
    D = np.linalg.norm(np.c_[u, v][:, None] - G[None], axis=2)
    i, j = linear_sum_assignment(D)
    assert D[i, j].max() < 0.06, (name, D[i, j].max())
    Q = np.full((len(X), nr * ncol, 3), np.nan)
    V = np.zeros((len(X), nr * ncol), bool)
    for a, b in zip(i, j):
        p = X[:, ids[a]].copy()
        f = np.arange(len(p))
        V[:, b] = np.isfinite(p[:, 0])
        for q in range(3):
            g = np.isfinite(p[:, q])
            p[:, q] = np.interp(f, f[g], p[g, q])
        Q[:, b] = np.c_[(p[:, [0, 2]] - c[[0, 2]]) @ e1, p[:, 1] - gy[0], (p[:, [0, 2]] - c[[0, 2]]) @ n]
    Q = Q.reshape(len(X), nr, ncol, 3)
    mask = np.isfinite(Q[0, :, :, 0])
    assert mask[0].all(), ("top marker missing", name)
    V = V.reshape(len(X), nr, ncol)
    dist = np.linalg.norm(Q - Q[:, :1], axis=-1)
    depth = np.linspace(0, L, nr)[None, :, None]
    V &= V[:, :1] & (dist <= 1.15 * depth + 0.01)
    return Q, mask, dt, {"max_assign_error": float(D[i, j].max()), "n": int(mask.sum()), "valid_share": float(V[:, 1:][:, mask[1:]].mean()), "V": V}

def iter_records(motions):
    for mot in motions:
        for grasp in ("hanger", "hands"):
            for size in ("A2", "A3"):
                for fab in WT:
                    for sp in ("slow", "fast"):
                        yield f"{fab}_{size}_{mot}_{sp}_{grasp}.csv", {"sample": f"{fab}_{size}", "fabric": fab, "size": size, "motion": mot, "speed": sp, "grasp": grasp}

def mean_top_half_speed(zf, name, size):
    Q, _, dt, info = load_grid(zf, name, size)
    q2 = (savgol_filter(Q, 13, 3, deriv=1, delta=dt, axis=0) ** 2).sum(-1)
    v2 = np.nanmean(np.where(info["V"], q2, np.nan).reshape(len(Q), -1), 1)
    v2 = v2[np.isfinite(v2)]
    return float(np.sort(v2)[len(v2) // 2:].mean())

def mu_rule(size, k=0.4):
    W, L = GEO[size][:2]
    return k * 1.2 * np.sqrt(W * L)

def replay_recording(zf, name, r, materials_fn, iterations=2):
    from xpbd.params import Kappa
    from xpbd.mesh import hanging_sheet
    from xpbd.solver import XPBDSolver

    Q, mask, dt, info = load_grid(zf, name, r["size"])
    Wc, Lc, nr, ncol = GEO[r["size"]]
    h = 0.025
    W, L = round(Wc / h) * h, round(Lc / h) * h
    top = savgol_filter(Q[:, 0], 9, 3, axis=0)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:60, 0].mean(0), axis=0), axis=1))]
    xm = d - d.mean()
    zr = np.linspace(0, Lc, nr)
    mats = materials_fn(r)
    nm = len(mats)
    sc = hanging_sheet(W=W, L=L, h=h, pattern="alternate", hinge_weights="isotropic", copies=nm, gap=0.5)
    sv = XPBDSolver(sc, Kappa(1 / 240, 1, iterations), mats)
    n1 = sc.n // nm
    base = sc.v0[:n1].astype(float)
    bx, by = base[:, 0] - base[:, 0].mean(), -base[:, 1]
    pin = np.where(sc.pinned[:n1])[0]
    k = np.clip(np.searchsorted(xm, bx[pin]) - 1, 0, ncol - 2)
    f = (bx[pin] - xm[k]) / (xm[k + 1] - xm[k])
    row = top[:, k] * (1 - f)[None, :, None] + top[:, k + 1] * f[None, :, None]
    fine = np.empty((2 * len(row) - 1,) + row.shape[1:])
    fine[::2] = row
    fine[1::2] = 0.5 * (row[1:] + row[:-1])
    xs, ys = np.unique(bx.round(5)), np.unique(by.round(5))
    idx = {(round(p, 5), round(q, 5)): i for i, (p, q) in enumerate(zip(bx, by))}
    ids, wt = [], []
    for a in range(nr):
        for b in range(ncol):
            i = int(np.clip(np.searchsorted(xs, xm[b]) - 1, 0, len(xs) - 2))
            j = int(np.clip(np.searchsorted(ys, zr[a]) - 1, 0, len(ys) - 2))
            p = np.clip((xm[b] - xs[i]) / (xs[i + 1] - xs[i]), 0, 1)
            q = np.clip((zr[a] - ys[j]) / (ys[j + 1] - ys[j]), 0, 1)
            ids.append([idx[(xs[i], ys[j])], idx[(xs[i + 1], ys[j])], idx[(xs[i], ys[j + 1])], idx[(xs[i + 1], ys[j + 1])]])
            wt.append([(1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q])
    ids, wt = np.array(ids), np.array(wt)[:, :, None]
    off = np.array([sc.v0[c * n1:(c + 1) * n1, 0].mean() for c in range(nm)])
    tgt = sc.v0.copy().astype(np.float32)

    def setpins(pos):
        for c in range(nm):
            tgt[pin + c * n1] = pos + [off[c], 0, 0]
        sv.targets.assign(tgt)

    setpins(fine[0])
    sv.set_state(sc.v0)
    sv.settle(1500, chunk=500)
    S = np.empty((len(row), nm, nr * ncol, 3), np.float32)

    def grab(frame_i):
        S[frame_i] = (sv.x.numpy().reshape(nm, n1, 3)[:, ids] * wt).sum(2)

    grab(0)
    for i in range(1, len(fine)):
        setpins(fine[i])
        sv.step_frames(1)
        if i % 2 == 0:
            grab(i // 2)
    S = S.reshape(len(row), nm, nr, ncol, 3)
    s0 = int(1 / dt)
    rs = S[:, :, 1:] - S[:, :, :1]
    rs = rs - rs[:60].mean(0)
    rm = Q[:, 1:] - Q[:, :1]
    rm = rm - rm[:60].mean(0)
    mk = mask[1:]
    ok = info.pop("V")[s0:, 1:] & mk[None]
    e2 = np.where(ok[:, None], ((rs[s0:] - np.nan_to_num(rm[s0:, None])) ** 2).sum(-1), 0.0)
    ref = float(np.sqrt((rm[s0:] ** 2).sum(-1)[ok].mean()))
    err = np.sqrt(e2.sum((0, 2, 3)) / ok.sum())
    err = np.where(np.isfinite(err), err, 9.0)
    det = {
        "ref_cm": 100 * ref,
        "edge_range_cm": 100 * float(np.ptp(Q[:, 0, :, 2].mean(1))),
        "lower_max_cm": 100 * float(np.abs(rm[s0:, -1, :, 2])[ok[:, -1]].max()),
        **info,
    }
    return err / ref, 100 * err, det

def main():
    from xpbd.params import Material

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", required=True, help="Path to tracking_dataset.zip from Zenodo 14644526")
    ap.add_argument("--mode", choices=("variants", "kscan"), default="variants")
    ap.add_argument("--iterations", type=int, default=2)
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.data_zip)
    t0 = time.time()
    mk = lambda w, mu, cd, w0: Material(w=w, mu=mu, B=w0 * 9.81 * 0.02 ** 3, tension_only=True, drag_cd=float(cd))
    recs, E, A = [], [], []
    if args.mode == "variants":
        CD = np.array([1.0, 1.7, 2.2, 2.8, 3.6, 4.6, 5.9, 7.5, 9.5])
        NM = ["none", "rule", "coltraro"]
        def mats(r):
            w = WT[r["fabric"]]
            a = COL[r["grasp"]]
            dl = a[0] + a[1] * (2 if r["size"] == "A2" else 1) + a[2] * r["V"] + a[3] * w
            r["s_rule"] = w / (w + mu_rule(r["size"]))
            r["s_publ"] = dl / w
            return [mk(ww, mm, cd, w) for ww, mm in ((w, 0.0), (w, mu_rule(r["size"])), (dl, w - dl)) for cd in CD]
        out = ROOT / "results" / f"m01_variants_it{args.iterations}_reproduced.json"
        motions = ("shake", "twist") if args.iterations == 2 else ("shake",)
    else:
        CD = np.array([2.8, 3.6, 4.6, 5.9, 7.5, 9.5])
        KS = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8]
        NM = [f"k{k}" for k in KS]
        mats = lambda r: [mk(WT[r["fabric"]], mu_rule(r["size"], k), cd, WT[r["fabric"]]) for k in KS for cd in CD]
        out = ROOT / "results" / "m01_kscan_reproduced.json"
        motions = ("shake", "twist")

    for name, r in iter_records(motions):
        r["V"] = mean_top_half_speed(zf, name, r["size"])
        e, a, det = replay_recording(zf, name, r, mats, args.iterations)
        r.update(det)
        recs.append(r)
        E.append(e.reshape(len(NM), -1))
        A.append(a.reshape(len(NM), -1))
        print(f"{name:42s} done [{time.time() - t0:.0f}s]", flush=True)

    E, A = np.array(E), np.array(A)
    smp = np.array([r["sample"] for r in recs])
    mo = np.array([r["motion"] for r in recs])
    sh, ac = np.zeros(E.shape[:2]), np.zeros(E.shape[:2])
    pick = {}
    for q in dict.fromkeys(smp.tolist()):
        j = E[(smp != q) & (mo == "shake")].mean(0).argmin(1)
        pick[q] = CD[j].tolist()
        z = smp == q
        sh[z] = E[z][:, np.arange(len(NM)), j]
        ac[z] = A[z][:, np.arange(len(NM)), j]
    json.dump({"names": NM, "CD": CD.tolist(), "records": recs, "E": E.round(4).tolist(), "shared": sh.round(4).tolist(), "shared_cm": ac.round(3).tolist(), "pick": pick}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"Wrote {out}")

if __name__ == "__main__":
    main()
