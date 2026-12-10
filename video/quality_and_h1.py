# Fabric region selection, quality control rules and video frequency analysis
import os
import io
import re
import json
import zipfile
import hashlib
import importlib.util
import xml.etree.ElementTree as ET
import numpy as np
from scipy import signal, ndimage, linalg, stats as sps

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G02B_LOCK_DIR = os.path.dirname(os.path.abspath(__file__))
OZYD2_TO_GM2 = 28.349523125 / 0.83612736
LBFIN2_TO_NM2 = 4.4482216152605 * 0.0254 ** 2
INCH = 0.0254
G_ACC = 9.81

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()

def jconv(o):
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [jconv(x) if isinstance(x, (np.floating, float)) else x for x in o.tolist()]
    raise TypeError(type(o))

def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=1, ensure_ascii=False)

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_g02b(expected_lib_sha, expected_settings_sha):
    lib = os.path.join(G02B_LOCK_DIR, "spectral_and_ssi.py")
    st = os.path.join(G02B_LOCK_DIR, "g02b_settings.json")
    if sha256_file(lib) != expected_lib_sha or sha256_file(st) != expected_settings_sha:
        raise RuntimeError("G0.2b lock files changed: refusing to run")
    spec = importlib.util.spec_from_file_location("g02b_lib", lib)
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G, load_json(st)

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

def _col_index(ref):
    s = re.match(r"([A-Z]+)", ref).group(1)
    v = 0
    for ch in s:
        v = v * 26 + ord(ch) - 64
    return v - 1

def parse_matprop(zip_path):
    zo = zipfile.ZipFile(zip_path)
    xname = [m for m in zo.namelist() if m.lower().endswith("matprop.xlsx") and "__macosx" not in m.lower()][0]
    zx = zipfile.ZipFile(io.BytesIO(zo.read(xname)))
    shared = []
    if "xl/sharedStrings.xml" in zx.namelist():
        root = ET.fromstring(zx.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % _NS["m"])))
    sheets = sorted(n for n in zx.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml", n))
    root = ET.fromstring(zx.read(sheets[0]))
    rows = []
    for r in root.iter("{%s}row" % _NS["m"]):
        vals = {}
        for c in r.findall("m:c", _NS):
            t = c.get("t")
            v = c.find("m:v", _NS)
            if t == "inlineStr":
                txt = "".join(x.text or "" for x in c.iter("{%s}t" % _NS["m"]))
            elif v is None:
                continue
            elif t == "s":
                txt = shared[int(v.text)]
            else:
                txt = v.text
            vals[_col_index(c.get("r"))] = txt
        if vals:
            rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
    hi = next(i for i, r in enumerate(rows) if any("area weight" in str(x).lower() for x in r))
    header = [str(x).strip() for x in rows[hi]]

    def col(word):
        return next(j for j, n in enumerate(header) if word in n.lower())
    c_fab, c_s, c_b, c_t, c_d, c_w = col("fabric number"), col("sample"), col("bending"), col("thickness"), col("density"), col("area weight")
    c_c = col("confidence")
    per = {}
    for r in rows[hi + 1:]:
        r = r + [""] * (len(header) - len(r))
        try:
            k = int(float(r[c_fab]))
            w = float(r[c_w])
            b = float(r[c_b])
        except (ValueError, TypeError):
            continue
        per.setdefault(k, []).append(dict(sample=str(r[c_s]).strip(), B_lbfin2=b, w_ozyd2=w,
                                          thickness_in=float(r[c_t]) if str(r[c_t]).strip() else None,
                                          density_lbin3=float(r[c_d]) if str(r[c_d]).strip() else None,
                                          confidence=int(float(r[c_c])) if str(r[c_c]).strip() else None))
    info = zo.getinfo(xname)
    return per, dict(member=xname, member_zip_datetime=list(info.date_time), header=header, n_fabrics=len(per),
                     n_rows=int(sum(len(v) for v in per.values())))

def gt_table(per, meta, variant="xlsx2014"):
    out = {}
    T = {int(k): v for k, v in meta["fabrics"].items()}
    for k in range(1, 31):
        s = per.get(k, [])
        if not s:
            continue
        w = float(np.mean([x["w_ozyd2"] for x in s]))
        B = float(np.mean([x["B_lbfin2"] for x in s]))
        Bg = float(np.exp(np.mean(np.log([x["B_lbfin2"] for x in s]))))
        if variant == "thesis2013":
            w, B = T[k]["w2013_ozyd2"], T[k]["B2013_lbfin2"]
            Bg = B
        elif variant == "png4" and k == 4:
            w = meta["png_fabric4_w_ozyd2"]
        elif variant == "drop_conflicts" and k in meta["gt_conflict_ids"]:
            continue
        m = T[k].get("mass2013_g")
        out[k] = dict(name=T[k]["name"], w_ozyd2=w, w_gm2=w * OZYD2_TO_GM2, w_kgm2=w * OZYD2_TO_GM2 / 1000.0,
                      B_lbfin2=B, B_geo_lbfin2=Bg, n_samples=len(s),
                      conf_min=min(x["confidence"] for x in s), conf_mean=float(np.mean([x["confidence"] for x in s])),
                      w_spec_kgm2=(m / 1000.0 / meta["specimen_nominal_area_m2"]) if m else None,
                      samples=s)
    return out

def pg_fs_from_topleft(tl):
    tl = np.asarray(tl, float)
    FPS_NOM = 500000 / 8333
    b = tl[:, 1]
    step0 = 512.0 / FPS_NOM
    inc = np.diff(b) - step0
    inc = (inc + 128) % 256 - 128 + step0
    u = np.concatenate([[b[0]], b[0] + np.cumsum(inc)])
    t = np.arange(len(u))
    p = np.polyfit(t, u, 1)
    r = u - np.polyval(p, t)
    m = np.abs(r - np.median(r)) < 40
    p = np.polyfit(t[m], u[m], 1)
    b2 = tl[:, 2]
    inc2 = (np.diff(b2)) % 256
    hist = np.bincount(inc2.astype(int), minlength=256).astype(float)
    hs = np.convolve(np.r_[hist[-4:], hist, hist[:4]], np.ones(9) / 9, "valid")
    pk2 = int(np.argmax(hs))
    circ = (inc2 - pk2 + 128) % 256 - 128
    near = np.abs(circ) <= 24
    pk2_ref = pk2 + float(np.mean(circ[near]))
    dbl = (2 * pk2_ref) % 256
    circ_d = (inc2 - dbl + 128) % 256 - 128
    cyc_px1 = 8000.0 * p[0] / 512.0
    cands = [(pk2_ref + 256 * kk) / 16.0 for kk in range(4, 14)]
    P_cyc = min(cands, key=lambda c: abs(c - cyc_px1))
    return dict(fps_px2=8000.0 / P_cyc, fps_px1=512.0 / p[0], frac_near_peak=float(near.mean()),
                frac_double=float((np.abs(circ_d) <= 24).mean()), n_frames=int(len(u)), n_outliers_px1=int((~m).sum()))

def pg_fs_check(d, S):
    T = S["timebase"]["pg"]
    ok = (T["fps_min"] <= d["fps_px2"] <= T["fps_max"] and d["frac_near_peak"] >= T["frac_near_peak_min"]
          and abs(d["fps_px2"] - d["fps_px1"]) <= T["px1_px2_max_diff"] and d["frac_double"] <= T["frac_double_max"])
    return bool(ok)

def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r

def poly_mask(poly, h, w):
    from matplotlib.path import Path
    yy, xx = np.mgrid[0:h, 0:w]
    return Path(np.asarray(poly, float)).contains_points(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(h, w)

def patch_reduce(a, ps, ny, nx, fn):
    return fn(a[:ny * ps, :nx * ps].reshape(ny, ps, nx, ps), axis=(1, 3)).ravel()

def strong_dir_series(z, lam_min, exclude=()):
    keep = np.asarray(z["keep"])
    Sxx, Syy, Sxy = (np.asarray(z[k])[keep] for k in ("Sxx", "Syy", "Sxy"))
    M = np.empty((len(keep), 2, 2))
    M[:, 0, 0] = Sxx; M[:, 1, 1] = Syy; M[:, 0, 1] = Sxy; M[:, 1, 0] = Sxy
    ev, evec = np.linalg.eigh(M)
    ok = ev[:, 1] >= lam_min
    if len(exclude):
        ok &= ~np.isin(keep, np.asarray(exclude, int))
    idx = np.flatnonzero(ok)
    X = np.einsum("tki,ki->tk", np.asarray(z["d"])[:, idx, :].astype(np.float64), evec[idx, :, 1])
    return X, keep[idx]

def motion_snr(z, fs, S, exclude=()):
    R = S["roi"]
    X, pids = strong_dir_series(z, S["channels"]["lam_min"], exclude)
    nper = int(round(R["seg_s"] * fs))
    f, P = signal.welch(X, fs=fs, window="hann", nperseg=nper, noverlap=3 * nper // 4, detrend="linear", axis=0)
    a = P[(f >= R["snr_band"][0]) & (f <= R["snr_band"][1])].mean(0)
    b = np.median(P[(f >= R["floor_band"][0]) & (f <= R["floor_band"][1])], 0)
    return pids, np.log10(a / b)

def id0_threshold(z0, fs0, S, exclude=()):
    _, m0 = motion_snr(z0, fs0, S, exclude)
    R = S["roi"]
    q = float(np.percentile(m0, R["id0_null_pct"]))
    return max(R["thr_min"], q + R["thr_margin"]), dict(id0_q=q, id0_max=float(m0.max()), id0_n=int(m0.size))

def _hull_from_patches(cells, ps):
    from scipy.spatial import ConvexHull
    r, c = cells
    pts = np.concatenate([np.c_[c * ps, r * ps], np.c_[(c + 1) * ps, r * ps], np.c_[c * ps, (r + 1) * ps],
                          np.c_[(c + 1) * ps, (r + 1) * ps]]).astype(float)
    hull = ConvexHull(pts)
    return pts[hull.vertices]

def roi_rule(z, fs, cam, thr, S, exclude=()):
    R, C = S["roi"], S["roi"][cam]
    ps, ny, nx = int(z["ps"]), int(z["ny"]), int(z["nx"])
    H, Wd = np.asarray(z["mean"]).shape
    pids, m = motion_snr(z, fs, S, exclude)
    grid = np.zeros(ny * nx, bool)
    grid[pids[m > thr]] = True
    valid = np.zeros(ny * nx, bool)
    valid[pids] = True
    G2 = grid.reshape(ny, nx)
    Gc = ndimage.binary_closing(np.pad(G2, 1), np.ones((3, 3), bool))[1:-1, 1:-1] | G2
    lab, nl = ndimage.label(Gc, np.ones((3, 3), int))
    info = dict(cam=cam, thr=thr, n_valid_patches=int(valid.sum()), n_moving=int(grid.sum()))
    hull = None
    sane = False
    fails = []
    if nl:
        sizes = ndimage.sum(Gc, lab, range(1, nl + 1))
        comp = lab == (1 + int(np.argmax(sizes)))
        comp = ndimage.binary_fill_holes(comp)
        info["comp_frac_of_moving"] = float((comp.ravel() & grid).sum() / max(grid.sum(), 1))
        if comp.sum() >= 3:
            hull = _hull_from_patches(np.nonzero(comp), ps)
    if hull is not None:
        hm = poly_mask(hull, H, Wd)
        info["hull_area_frac"] = float(hm.mean())
        cy, cx = np.argwhere(hm).mean(0)
        info["hull_centroid_xy"] = [float(cx), float(cy)]
        inside = patch_reduce(hm, ps, ny, nx, np.mean) >= 0.5
        info["moving_frac_in_hull"] = float((grid & inside).sum() / max((valid & inside).sum(), 1))
        if not (C["hull_frac_range"][0] <= info["hull_area_frac"] <= C["hull_frac_range"][1]):
            fails.append("hull_area_frac")
        if info["comp_frac_of_moving"] < R["comp_frac_min"]:
            fails.append("comp_frac")
        if info["moving_frac_in_hull"] < R["moving_frac_in_hull_min"]:
            fails.append("moving_frac_in_hull")
        pc = np.asarray(C["prior_centroid_xy"])
        if np.hypot(cx - pc[0], cy - pc[1]) > C["prior_centroid_tol_px"]:
            fails.append("centroid_far_from_prior")
        sane = not fails
    else:
        fails.append("no_component")
    if sane:
        din = ndimage.distance_transform_edt(hm)
        dout = ndimage.distance_transform_edt(~hm)
        mode = "AUTO"
    else:
        quads = [np.asarray(q, float) for q in C["pilot_quads"]]
        inter = np.ones((H, Wd), bool)
        uni = np.zeros((H, Wd), bool)
        for q in quads:
            qm = poly_mask(q, H, Wd)
            inter &= qm
            uni |= qm
        din = ndimage.distance_transform_edt(inter)
        dout = ndimage.distance_transform_edt(~uni)
        mode = "FALLBACK"
        hull = None
    fab_frac = patch_reduce(din >= C["E"], ps, ny, nx, np.mean)
    bg_ok = patch_reduce(dout >= C["D_bg"], ps, ny, nx, np.min)
    psat = np.asarray(z["psat"])
    fab_ids = np.flatnonzero(fab_frac >= R["fab_frac_min"])
    bg_ids = np.flatnonzero((bg_ok > 0) & (psat < R["sat_max"]))
    if len(exclude):
        fab_ids = fab_ids[~np.isin(fab_ids, exclude)]
        bg_ids = bg_ids[~np.isin(bg_ids, exclude)]
    msnr = dict(zip(pids.tolist(), m.tolist()))
    fm = [msnr[p] for p in fab_ids if p in msnr]
    info.update(mode=mode, sanity_fails=fails, n_fab_patches=int(len(fab_ids)), n_bg_patches=int(len(bg_ids)),
                fab_median_snr=float(np.median(fm)) if fm else None,
                fab_frac_above_thr=float(np.mean(np.asarray(fm) > thr)) if fm else None)

    info["fabric_present"] = bool(fm) and (mode == "AUTO" or info["fab_frac_above_thr"] >= R["fallback_present_frac_min"])
    info["hull_xy"] = None if hull is None else [[float(a), float(b)] for a, b in hull]
    return info, fab_ids, bg_ids, dict(grid_snr=_grid(pids, m, ny, nx), moving=grid.reshape(ny, nx))

def _grid(pids, v, ny, nx):
    g = np.full(ny * nx, np.nan)
    g[pids] = v
    return g.reshape(ny, nx)

def seg_periodograms(X, fs, C):
    f, _, Z = signal.stft(X.T, fs=fs, window="hann", nperseg=C["nperseg"], noverlap=C["noverlap"],
                          detrend="linear", boundary=None, padded=False)
    seg = (np.abs(Z) ** 2).mean(0)
    win = signal.get_window("hann", C["nperseg"])
    scale = 2.0 * np.sum(win) ** 2 / (fs * np.sum(win ** 2))
    return f, seg * scale

def _robust_stats(f, P, O):
    fb = (f >= O["floor_band"][0]) & (f <= O["floor_band"][1])
    fl = float(np.median(P[fb]))
    Ps = np.maximum(P - fl, 0)
    b2 = (f >= O["centroid2_band"][0]) & (f <= O["centroid2_band"][1])
    c2 = float(np.sum(f[b2] * Ps[b2]) / np.sum(Ps[b2])) if np.sum(Ps[b2]) > 0 else np.nan
    pb = (f >= O["peak_band"][0]) & (f <= O["peak_band"][1])
    sm = np.convolve(Ps, np.ones(O["peak_smooth_bins"]) / O["peak_smooth_bins"], "same")
    i = np.flatnonzero(pb)[int(np.argmax(sm[pb]))]
    pk = float(f[i])
    if 0 < i < len(f) - 1:
        y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            pk = float(f[i] + 0.5 * (y0 - y2) / den * (f[1] - f[0]))
    return dict(peak_hz=pk, centroid_0p25_2=c2)

def robust_outcomes(X, fs, C, O, seed):
    f, seg = seg_periodograms(X, fs, C)
    nseg = seg.shape[1]
    point = _robust_stats(f, seg.mean(1), O)
    rng = np.random.default_rng(seed)
    L = C["block_segments"]
    nb = int(np.ceil(nseg / L))
    reps = {k: [] for k in point}
    for _ in range(C["B"]):
        st = rng.integers(0, nseg - L + 1, size=nb)
        idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:nseg]
        s = _robust_stats(f, seg[:, idx].mean(1), O)
        for k in s:
            reps[k].append(s[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in reps.items()}
    return dict(point=point, ci95=ci), f, seg.mean(1)

def floor_and_excess(f, P, band, floor_band):
    fb = (f >= floor_band[0]) & (f <= floor_band[1])
    fl = float(np.median(P[fb]))
    b = (f >= band[0]) & (f <= band[1])
    return fl, float(np.sum(np.maximum(P[b] - fl, 0)) * (f[1] - f[0]))

def camera_translation(z, ids, lam_min):
    keep = np.asarray(z["keep"])
    pos = {int(p): i for i, p in enumerate(keep)}
    sel = [p for p in ids if int(p) in pos]
    if not sel:
        return None, 0
    S = np.stack([np.array([[z["Sxx"][p], z["Sxy"][p]], [z["Sxy"][p], z["Syy"][p]]]) for p in sel])
    lmax = np.linalg.eigvalsh(S)[:, 1]
    use = lmax >= lam_min
    if use.sum() < 3:
        return None, int(use.sum())
    S = S[use]
    rows = np.array([pos[int(p)] for p in np.asarray(sel)[use]])
    d = np.asarray(z["d"])[:, rows, :].astype(np.float64)
    rhs = np.einsum("kij,tkj->ti", S, d)
    t = np.linalg.solve(S.sum(0), rhs.T).T
    return t, int(use.sum())

def map_ids(ids, nx_from, nx_to, ny_to):
    r, c = np.divmod(np.asarray(ids, int), nx_from)
    ok = (r < ny_to) & (c < nx_to)
    return r[ok] * nx_to + c[ok]

def line_ratio_local(f, P, fq, ring):
    i0 = int(np.argmin(np.abs(f - fq)))
    lo, hi = max(i0 - 1, 1), min(i0 + 1, len(P) - 2)
    i = lo + int(np.argmax(P[lo:hi + 1]))
    rm = (np.abs(f - fq) > ring[0]) & (np.abs(f - fq) < ring[1])
    return float(P[i] / np.median(P[rm])), bool(P[i] > P[i - 1] and P[i] > P[i + 1])

def ols(y, X):
    A = np.c_[np.ones(len(y)), X]
    return np.linalg.lstsq(A, y, rcond=None)[0]

def boot_idx(n, B, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))

def boot_summary(theta, reps, alt="greater"):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    B = len(reps)
    p_one = (1 + np.sum(reps <= 0)) / (B + 1) if alt == "greater" else (1 + np.sum(reps >= 0)) / (B + 1)
    return dict(estimate=float(theta), ci95=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                ci90=[float(np.percentile(reps, 5)), float(np.percentile(reps, 95))],
                p_one_sided=float(p_one), B_valid=int(B))

def partial_tau(x, y, z):
    txy = sps.kendalltau(x, y).statistic
    txz = sps.kendalltau(x, z).statistic
    tyz = sps.kendalltau(y, z).statistic
    den = np.sqrt(max((1 - txz ** 2) * (1 - tyz ** 2), 1e-12))
    return float((txy - txz * tyz) / den)

def partial_spearman(x, y, z):
    rx, ry, rz = sps.rankdata(x), sps.rankdata(y), sps.rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])

def holm(pvals, alpha):
    names = list(pvals)
    p = np.array([pvals[n] for n in names])
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (m - j) * p[i]))
        adj[i] = run
    rej = {}
    stop = False
    for j, i in enumerate(order):
        if not stop and p[i] <= alpha / (m - j):
            rej[names[i]] = True
        else:
            stop = True
            rej[names[i]] = False
    return {n: dict(p=float(p[i]), p_holm=float(adj[i]), rejected=bool(rej[n])) for i, n in enumerate(names)}

def beam_lambda1(beta, n_el=300):
    h = 1.0 / n_el
    gp, gw = np.polynomial.legendre.leggauss(5)
    s = 0.5 * (gp + 1)
    N = np.stack([1 - 3 * s ** 2 + 2 * s ** 3, (s - 2 * s ** 2 + s ** 3), 3 * s ** 2 - 2 * s ** 3, (-s ** 2 + s ** 3)])
    dN = np.stack([(-6 * s + 6 * s ** 2), 1 - 4 * s + 3 * s ** 2, (6 * s - 6 * s ** 2), -2 * s + 3 * s ** 2]) / h
    d2 = np.stack([(-6 + 12 * s), (-4 + 6 * s), (6 - 12 * s), (-2 + 6 * s)]) / h ** 2
    nd = 2 * (n_el + 1)
    K = np.zeros((nd, nd)); M = np.zeros((nd, nd))
    wg = 0.5 * h * gw
    for e in range(n_el):
        T = 1 - (e * h + h * s)
        Ke = beta * (d2 * wg) @ d2.T + (dN * (wg * T)) @ dN.T
        Me = (N * wg) @ N.T
        i = 2 * e
        K[i:i + 4, i:i + 4] += Ke
        M[i:i + 4, i:i + 4] += Me
    return float(linalg.eigh(K[2:, 2:], M[2:, 2:], eigvals_only=True, subset_by_index=[0, 0])[0])

def lambda_table(log10_beta):
    return np.array([beam_lambda1(10.0 ** b) for b in log10_beta]), beam_lambda1(0.0)

class Lam:

    def __init__(self, tab):
        self.lb = np.asarray(tab["log10_beta"], float)
        self.ll = np.log(np.asarray(tab["lambda1"], float))
        self.l0 = float(np.log(tab["lambda1_beta0"]))

    def loglam(self, beta):
        beta = np.asarray(beta, float)
        out = np.full(beta.shape, self.l0)
        pos = beta > 0
        lb = np.log10(np.where(pos, beta, 1.0))
        v = np.interp(lb, self.lb, self.ll, left=np.nan, right=np.nan)
        lo = pos & (lb < self.lb[0])
        hi = pos & (lb > self.lb[-1])
        v = np.where(lo, self.l0, v)
        slope = (self.ll[-1] - self.ll[-2]) / (self.lb[-1] - self.lb[-2])
        v = np.where(hi, self.ll[-1] + slope * (lb - self.lb[-1]), v)
        return np.where(pos, v, out)

def model_terms(lam, q, w, sig_grid, mu_grid, Lrel=None):
    Lr = np.ones_like(q) if Lrel is None else np.asarray(Lrel, float)
    bend = 0.5 * lam.loglam(np.asarray(sig_grid)[:, None] * (q / Lr ** 3)[None, :]) - 0.5 * np.log(Lr)[None, :]
    air = 0.5 * np.log(w[None, :] / (w[None, :] + np.asarray(mu_grid)[:, None]))
    return bend, air

def fit_grid(y, bend, air, idx):
    yi = y[idx]
    if air is None:
        R = yi[None, :] - bend[:, idx]
        a = R.mean(1)
        sse = ((R - a[:, None]) ** 2).sum(1)
        s = int(np.argmin(sse))
        return s, None, float(a[s]), float(sse[s])
    R = yi[None, None, :] - bend[:, None, idx] - air[None, :, idx]
    a = R.mean(2)
    sse = ((R - a[..., None]) ** 2).sum(2)
    s, m = np.unravel_index(int(np.argmin(sse)), sse.shape)
    return int(s), int(m), float(a[s, m]), float(sse[s, m])

def loo_models(y, w, q, lam, grids, Lrel=None, fix_sigma0=False):
    n = len(y)
    sg = np.array([0.0] + list(10.0 ** np.arange(*grids["log10_sigma"]))) if not fix_sigma0 else np.array([0.0])
    mg = np.arange(*grids["mu"])
    bend, air = model_terms(lam, q, w, sg, mg, Lrel)
    pred = {k: np.full(n, np.nan) for k in ("M0", "M1", "Mc", "Mlin")}
    par = {k: [None] * n for k in ("M0", "M1")}
    xl, zl = np.log(w), np.log(q)
    for k in range(n):
        idx = np.r_[0:k, k + 1:n]
        s0, _, a0, _ = fit_grid(y, bend, None, idx)
        pred["M0"][k] = a0 + bend[s0, k]
        par["M0"][k] = dict(a=a0, sigma=float(sg[s0]))
        s1, m1, a1, _ = fit_grid(y, bend, air, idx)
        pred["M1"][k] = a1 + bend[s1, k] + air[m1, k]
        par["M1"][k] = dict(a=a1, sigma=float(sg[s1]), mu=float(mg[m1]))
        pred["Mc"][k] = y[idx].mean()
        c = ols(y[idx], np.c_[xl[idx], zl[idx]])
        pred["Mlin"][k] = c[0] + c[1] * xl[k] + c[2] * zl[k]
    allidx = np.arange(n)
    s0, _, a0, sse0 = fit_grid(y, bend, None, allidx)
    s1, m1, a1, sse1 = fit_grid(y, bend, air, allidx)
    full = dict(M0=dict(a=a0, sigma=float(sg[s0]), sse=sse0, at_grid_edge=bool(s0 == len(sg) - 1)),
                M1=dict(a=a1, sigma=float(sg[s1]), mu=float(mg[m1]), sse=sse1,
                        mu_at_grid_edge=bool(m1 == len(mg) - 1), sigma_at_grid_edge=bool(s1 == len(sg) - 1)))
    return dict(pred=pred, par=par, full=full, sigma_grid=sg, mu_grid=mg)

def invert_w(yk, a, sigma, mu, Bk, lam, wlim):
    if mu <= 0:
        return np.nan, "mu_zero"
    wg = np.geomspace(wlim[0], wlim[1], 2001)
    g = a + 0.5 * lam.loglam(sigma * Bk / wg) + 0.5 * np.log(wg / (wg + mu)) - yk
    if g[0] >= 0:
        return float(wg[0]), "censored_low"
    if g[-1] < 0:
        return float(wg[-1]), "censored_high"
    i = int(np.flatnonzero(g >= 0)[0])
    t = -g[i - 1] / (g[i] - g[i - 1])
    return float(np.exp(np.log(wg[i - 1]) + t * (np.log(wg[i]) - np.log(wg[i - 1])))), "ok"

def lin_ccc(a, b):
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    return float(2 * np.mean((a - ma) * (b - mb)) / (va + vb + (ma - mb) ** 2))

def _welch_band(x, fs, C, band):
    f, P = signal.welch(np.asarray(x, np.float64), fs=fs, window="hann", nperseg=C["nperseg"], noverlap=C["noverlap"],
                        detrend="linear", axis=0)
    if P.ndim > 1:
        P = P.sum(1)
    b = (f >= band[0]) & (f <= band[1])
    return float(np.sum(P[b]) * (f[1] - f[0]))

def process_video(z, fs, cam, z0, fs0, thr, S, G, Sg, seed, exclude=(), keep_channels=False):
    T = int(np.asarray(z["d"]).shape[0])
    out = dict(cam=cam, fs=float(fs), n_frames=T, duration_s=T / fs)
    info, fab_ids, bg_ids, maps = roi_rule(z, fs, cam, thr, S, exclude)
    out["roi"] = info
    Rch = dict(lam_min=S["channels"]["lam_min"], lam_ratio_max=S["channels"]["lam_ratio_max"])
    Xf, pf, _ = G.channel_matrix(z, fab_ids, Rch)
    Xb, pb, _ = G.channel_matrix(z, bg_ids, Rch)
    out["n_fab_channels"], out["n_bg_channels"] = int(Xf.shape[1]), int(Xb.shape[1])
    C = S["outcome"][cam]
    Sg_c = dict(Sg)
    Sg_c["centroid"] = C
    O = S["outcome"]["robust"]
    spectra = {}
    if Xf.shape[1] >= 1:
        out["centroid"] = G.centroid_stats(Xf, fs, Sg_c)
        rob, f, Pf = robust_outcomes(Xf, fs, C, O, seed)
        out["robust"] = rob
        spectra["f"], spectra["P_fab"] = f, Pf
        fl_f, E_fab = floor_and_excess(f, Pf, S["exclusion"]["camera"]["band"], O["floor_band"])
        out["fab_excess_0p2_2"] = E_fab
    else:
        out["centroid"] = None
        out["robust"] = None
        E_fab = np.nan

    A = S["bg_audit"]
    if Xb.shape[1] >= 1 and out["robust"] is not None:
        out["bg_centroid"] = G.centroid_stats(Xb, fs, Sg_c)
        fb_, Pb = seg_periodograms(Xb, fs, C)
        Pb = Pb.mean(1)
        spectra["P_bg"] = Pb
        _, E_bg = floor_and_excess(fb_, Pb, A["band"], O["floor_band"])
        lr, loc = line_ratio_local(fb_, Pb, out["robust"]["point"]["peak_hz"], A["ring"])
        out["bg_audit"] = dict(excess_share=E_bg / E_fab if E_fab > 0 else None, line_ratio_at_peak=lr,
                               local_peak=loc, bg_line_at_peak=bool(loc and lr >= A["line_ratio_max"]))
    else:
        out["bg_centroid"] = None
        out["bg_audit"] = None

    Cm = S["exclusion"]["camera"]
    lam_min = S["channels"]["lam_min"]
    t, nuse = camera_translation(z, bg_ids, lam_min)
    cam_res = dict(n_bg_patches_used=nuse, available=bool(t is not None and nuse >= Cm["min_bg_patches"]))
    if cam_res["available"] and z0 is not None and out["robust"] is not None:
        ids0 = map_ids(bg_ids, int(z["nx"]), int(z0["nx"]), int(z0["ny"]))
        t0, nuse0 = camera_translation(z0, ids0, lam_min)
        P_cam = _welch_band(t, fs, C, Cm["band"])
        cam_res.update(P_cam_0p2_2=P_cam, n_bg_patches_used_id0=nuse0,
                       share_of_fabric=(0.5 * P_cam / E_fab) if E_fab > 0 else None)
        if t0 is not None:
            P_cam0 = _welch_band(t0, fs0, C, Cm["band"])
            cam_res.update(P_cam_id0=P_cam0, ratio_vs_id0=P_cam / P_cam0 if P_cam0 > 0 else None)
        cam_res["camera_motion"] = bool(cam_res.get("ratio_vs_id0") is not None and cam_res["ratio_vs_id0"] > Cm["ratio_vs_id0_max"]
                                        and cam_res["share_of_fabric"] is not None and cam_res["share_of_fabric"] > Cm["share_max"])
    out["camera"] = cam_res
    out["_spectra"] = spectra
    out["_maps"] = maps
    out["_fab_ids"], out["_bg_ids"] = fab_ids, bg_ids
    if keep_channels:
        out["_Xf"], out["_Xb"] = Xf, Xb
    return out

def pole_candidates(Xf, Xb, z, fs, Sg, S, seed):
    G = _G_holder["G"]
    A = dict(Sg["accept"])
    for kk in ("ci_rel_width", "fdd_prom_db"):
        if isinstance(A[kk], str):
            A[kk] = np.inf if A[kk] == "inf" else -np.inf
    rf = G.analyse_region(Xf, fs, Sg, seed, keep_diag=True)
    rb = G.analyse_region(Xb, fs, Sg, seed + 500, keep_diag=True) if Xb.shape[1] >= 2 else None
    bg_acc = []
    if rb is not None:
        for bn, bo in rb["bands"].items():
            for c in bo["cands"]:
                ok, _, _ = G.accept_core(c, A, Sg)
                if ok:
                    bg_acc.append(dict(band=bn, f=c["f"], z=c["z"]))
    C = S["outcome"]["canon"]
    flick = None
    if S["poles"]["flicker_series"] in z:
        flick = signal.welch(np.asarray(z[S["poles"]["flicker_series"]], np.float64), fs=fs, window="hann",
                             nperseg=C["nperseg"], noverlap=C["noverlap"], detrend="linear")
    cands = []
    for bn, bo in rf["bands"].items():
        for c in bo["cands"]:
            ok, fails, bs = G.accept_core(c, A, Sg)
            d = dict(band=bn, f=c["f"], z=c["z"], n_orders=c["n_orders"], core_pass=ok, core_fails=fails,
                     boot_frac=bs["boot_frac"], ci_rel=bs["ci_rel"], f_ci=bs["f_ci"], fdd_prom_db=c["fdd_prom_db"],
                     fdd_mac=c["fdd_mac"], floor_snr=c["floor_snr"])
            d["A7_floor_pass"] = bool(c["floor_snr"] >= A["floor_snr_min"])
            lo_, hi_ = (bs["f_ci"] if np.all(np.isfinite(bs["f_ci"])) else [c["f"], c["f"]])
            w = Sg["background"]["ci_widen"]
            d["B1_bg_present"] = bool(any(abs(b["f"] - c["f"]) / c["f"] <= Sg["background"]["match_rel"]
                                          or lo_ * (1 - w) <= b["f"] <= hi_ * (1 + w) for b in bg_acc))
            if rb is not None:
                ff, s1, _, _ = rb["bands"][bn]["_diag"]["fdd"]
                lr, loc = line_ratio_local(ff, s1, c["f"], Sg["line"]["ring"])
                d["B2_bg_line_ratio"], d["B2_bg_local_peak"] = lr, loc
                d["B2_bg_line"] = bool(loc and lr >= Sg["background"]["line_ratio_max"][bn])
            else:
                d["B2_bg_line_ratio"], d["B2_bg_local_peak"], d["B2_bg_line"] = None, None, False
            if flick is not None:
                lrf, _ = line_ratio_local(flick[0], flick[1], c["f"], Sg["line"]["ring"])
                d["FL_line_ratio"] = lrf
                d["FL_flicker"] = bool(lrf >= S["poles"]["flicker_line_ratio_max"])
            else:
                d["FL_line_ratio"], d["FL_flicker"] = None, False
            d["width_hz"] = 2 * c["z"] * c["f"]
            cands.append(d)
    return dict(cands=cands, bg_accepted=bg_acc, bg_available=rb is not None,
                n_samples={bn: bo["n_samples"] for bn, bo in rf["bands"].items()})

_G_holder = {}

def set_g02b(G):
    _G_holder["G"] = G

def _boot_slope(x, y, idx):
    xm, ym = x[idx], y[idx]
    xc = xm - xm.mean(1, keepdims=True)
    yc = ym - ym.mean(1, keepdims=True)
    den = (xc * xc).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (xc * yc).sum(1) / den, np.nan)

def _boot_ols2(x, z, y, idx):
    xm, zm, ym = x[idx], z[idx], y[idx]
    n = xm.shape[1]
    A = np.stack([np.ones_like(xm), xm, zm], 2)
    AtA = np.einsum("bni,bnj->bij", A, A)
    Aty = np.einsum("bni,bn->bi", A, ym)
    ok = np.abs(np.linalg.det(AtA)) > 1e-10 * n ** 3
    out = np.full(len(xm), np.nan)
    out[ok] = np.linalg.solve(AtA[ok], Aty[ok][..., None])[:, 1, 0]
    return out

def slope_L_bound(x, d):
    xc = x - x.mean()
    return float(d * np.abs(xc).sum() / (xc ** 2).sum())

def perm_pvalues(x, zq, y, b1, c1, n_perm, seed):
    n = len(y)
    rng = np.random.default_rng(seed)
    perm = np.array([rng.permutation(n) for _ in range(n_perm)])
    xc0 = x - x.mean()
    ps = (y[perm] - y.mean()) @ xc0 / np.sum(xc0 ** 2)
    p_a = float((1 + np.sum(ps >= b1)) / (n_perm + 1))
    cz = ols(y, zq[:, None])
    fit_z = cz[0] + cz[1] * zq
    yp = fit_z[None, :] + (y - fit_z)[perm]
    A = np.c_[np.ones(n), x, zq]
    coefs = np.linalg.lstsq(A, yp.T, rcond=None)[0][1]
    p_b = float((1 + np.sum(coefs >= c1)) / (n_perm + 1))
    return p_a, p_b

def h1_battery(y, w, B, lam, St, seed, n_boot=None, grids=None, Lrel=None, extras=True):
    y, w, B = (np.asarray(v, float) for v in (y, w, B))
    n = len(y)
    x = np.log(w)
    zq = np.log(B / w)
    nb = n_boot or St["B"]
    idx = boot_idx(n, nb, seed)
    out = dict(n=n)
    b1 = float(ols(y, x[:, None])[1])
    out["H1a"] = boot_summary(b1, _boot_slope(x, y, idx))
    c1 = float(ols(y, np.c_[x, zq])[1])
    out["H1b"] = boot_summary(c1, _boot_ols2(x, zq, y, idx))
    p_pa, p_pb = perm_pvalues(x, zq, y, b1, c1, St["n_perm"], seed + 1)
    out["H1a"]["p_perm"] = p_pa
    out["H1b"]["p_perm_freedman_lane"] = p_pb
    out["H1a"]["p_for_holm"] = max(out["H1a"]["p_one_sided"], p_pa)
    out["H1b"]["p_for_holm"] = max(out["H1b"]["p_one_sided"], p_pb)
    loo = loo_models(y, w, B / w, lam, grids or St["grids"], Lrel)
    e = {k: y - v for k, v in loo["pred"].items()}
    d = e["M0"] ** 2 - e["M1"] ** 2
    out["H1c"] = boot_summary(float(d.mean()), d[idx].mean(1))
    out["H1c"]["p_for_holm"] = out["H1c"]["p_one_sided"]
    out["H1c"].update(rmse_loo={k: float(np.sqrt(np.mean(v ** 2))) for k, v in e.items()},
                      full_fit=loo["full"])
    hb = holm({"H1a": out["H1a"]["p_for_holm"], "H1b": out["H1b"]["p_for_holm"], "H1c": out["H1c"]["p_for_holm"]},
              St["alpha_one_sided"])
    out["holm"] = hb
    dL = 0.25 * np.log(St["L_range_in"][1] / St["L_range_in"][0])
    out["b_L_worst_case"] = slope_L_bound(x, dL)
    out["decision"] = dict(
        tested=bool(n >= St["n_min"]),
        H1a=bool(hb["H1a"]["rejected"] and b1 > 0 and out["H1a"]["ci95"][0] > 0),
        H1b=bool(hb["H1b"]["rejected"] and c1 > 0 and out["H1b"]["ci95"][0] > 0),
        H1c=bool(hb["H1c"]["rejected"] and out["H1c"]["ci95"][0] > 0),
        contradicted=bool(out["H1a"]["ci95"][1] < 0),
        robust_to_hang_length=bool(out["H1a"]["ci95"][0] > out["b_L_worst_case"]))
    out["decision"]["H1_supported"] = bool(out["decision"]["tested"] and out["decision"]["H1a"] and out["decision"]["H1b"])
    out["decision"]["air_model_preferred"] = bool(out["decision"]["H1_supported"] and out["decision"]["H1c"])
    out["p_H1_for_paper_family"] = float(max(out["H1a"]["p_for_holm"], out["H1b"]["p_for_holm"]))
    out["_loo"] = loo
    out["_e"] = e
    if not extras:
        return out

    ex = {}
    sub = idx[:2000]
    ex["kendall_tau"] = boot_summary(float(sps.kendalltau(x, y).statistic),
                                     [sps.kendalltau(x[i], y[i]).statistic for i in sub])
    ex["spearman"] = float(sps.spearmanr(x, y).statistic)
    ts = sps.theilslopes(y, x)
    ex["theil_sen"] = boot_summary(float(ts.slope), [sps.theilslopes(y[i], x[i]).slope if np.ptp(x[i]) > 0 else np.nan
                                                     for i in sub])
    ex["partial_tau_logw_given_logBw"] = boot_summary(partial_tau(x, y, zq), [partial_tau(x[i], y[i], zq[i]) for i in sub])
    ex["partial_spearman_logw_given_logBw"] = boot_summary(partial_spearman(x, y, zq),
                                                           [partial_spearman(x[i], y[i], zq[i]) for i in sub])
    ex["coef_logw_given_logB"] = boot_summary(float(ols(y, np.c_[x, np.log(B)])[1]), _boot_ols2(x, np.log(B), y, idx))

    lpd = {}
    for kname, npar in (("M0", 2), ("M1", 3), ("Mc", 1), ("Mlin", 3)):
        ee = e[kname]
        s2 = np.array([np.sum(np.delete(ee, k) ** 2) / max(n - 1 - npar, 1) for k in range(n)])
        lpd[kname] = float(np.sum(-0.5 * np.log(2 * np.pi * s2) - 0.5 * ee ** 2 / s2))
    ex["loo_lpd_gauss_approx"] = lpd

    tol = {k: np.maximum(np.abs(v) - dL, 0) for k, v in e.items()}
    dtol = tol["M0"] ** 2 - tol["M1"] ** 2
    ex["H1c_L_tolerant"] = boot_summary(float(dtol.mean()), dtol[idx].mean(1))
    out["extras"] = ex
    return out

def h3_camera_scale(y, w, B, loo, lam, wlim):
    n = len(y)
    wh = np.full(n, np.nan)
    st = []
    for k in range(n):
        p = loo["par"]["M1"][k]
        v, s = invert_w(y[k], p["a"], p["sigma"], p["mu"], B[k], lam, wlim)
        wh[k] = v
        st.append(s)
    return wh, st

def h3_stats(wh, w, B, wspec, nb, seed):
    ok = np.isfinite(wh)
    out = dict(n_estimated=int(ok.sum()), n_total=int(len(wh)))
    if ok.sum() < 5:
        return out
    a, b, lb = np.log(wh[ok]), np.log(w[ok]), np.log(B[ok])
    n = len(a)
    idx = boot_idx(n, nb, seed)
    out["kendall_tau"] = boot_summary(float(sps.kendalltau(a, b).statistic), [sps.kendalltau(a[i], b[i]).statistic for i in idx])
    out["pearson_log"] = boot_summary(float(np.corrcoef(a, b)[0, 1]), [np.corrcoef(a[i], b[i])[0, 1] for i in idx])
    out["partial_tau_given_logB"] = boot_summary(partial_tau(a, b, lb), [partial_tau(a[i], b[i], lb[i]) for i in idx])
    out["median_abs_log_err_lab"] = float(np.median(np.abs(a - b)))
    out["median_log_ratio_lab"] = float(np.median(a - b))
    if wspec is not None:
        ws = np.asarray(wspec, float)[ok]
        out["median_abs_log_err_specimen"] = float(np.median(np.abs(a - np.log(ws))))
        out["kendall_tau_specimen"] = float(sps.kendalltau(a, np.log(ws)).statistic)
    return out

def tost_pooled(yc, yp, margin_rel, nb, seed):
    d = np.log(np.asarray(yp, float) / np.asarray(yc, float))
    n = len(d)
    idx = boot_idx(n, nb, seed)
    reps = d[idx].mean(1)
    ci90 = [float(np.percentile(reps, 5)), float(np.percentile(reps, 95))]
    m = float(np.log(1 + margin_rel))
    return dict(n=n, mean_log_ratio=float(d.mean()), ci90=ci90, margin_log=m, equivalent=bool(-m < ci90[0] and ci90[1] < m),
                frac_within_margin=float(np.mean(np.abs(d) <= m)), max_abs_log_ratio=float(np.abs(d).max()),
                ccc_log=lin_ccc(np.log(np.asarray(yc, float)), np.log(np.asarray(yp, float))))
