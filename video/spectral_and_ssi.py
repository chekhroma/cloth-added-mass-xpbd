# Spectral centroid, noise floor and SSI-COV modal identification utilities
import json
import hashlib
import numpy as np
from scipy import signal, ndimage

FS_CANON = 30000.0 / 1001.0

BASE_SETTINGS = dict(
    version="G02b-2",
    fs_nominal=FS_CANON,
    fs_tolerance_rel=0.002,
    min_record_s=240.0,

    canon_quads={"1": [[225, 120], [775, 5], [795, 512], [245, 487]],
                 "17": [[245, 112], [802, 0], [852, 482], [250, 472]],
                 "30": [[235, 112], [800, 3], [802, 477], [255, 472]]},
    region=dict(E=8, D=24, sat_max=0.05, fab_frac_min=0.95, lam_min=2.0, lam_ratio_max=25.0,
                sil_smooth=15, sil_thr=0.2, sil_eps=0.05, closing_r=25),

    roi=dict(dog_sigma=[1.0, 4.0], search_px=20, max_shift_px=16.0, ncc_bg_min=0.50, ncc_fab_min=0.50),
    trim_s=10.0,
    bands=dict(
        low=dict(f_lo=0.20, f_hi=1.50, clust_lo=0.15, clust_hi=1.60, decim=8, fir_taps=601, fir_cut=1.65,
                 kaiser_beta=8.0, hp_hz=0.10, hp_order=2, k_pca=8, i_block=26, orders=list(range(4, 65, 2)),
                 fdd_nperseg=256, fdd_noverlap=128),
        high=dict(f_lo=1.50, f_hi=5.00, clust_lo=1.40, clust_hi=5.20, decim=2, fir_taps=301, fir_cut=5.6,
                  kaiser_beta=8.0, hp_hz=1.20, hp_order=4, k_pca=8, i_block=16, orders=list(range(4, 65, 2)),
                  fdd_nperseg=1024, fdd_noverlap=512),
    ),
    stab=dict(df=0.01, dz=0.20, mac=0.95),
    clust_gap=0.01, zeta_max=0.30, cand_min_orders=3,
    boot=dict(B=200, block_s=12.0, min_blocks=20, match_tol=0.05, seed=20261007,
              m_grid=[3, 5, 8, 10, 12, 15, 20], mac_grid=[0.0, 0.5, 0.8, 0.9]),
    fdd=dict(tol_rel=0.03, tol_bins=1.5, wlen_hz=0.30),
    psd=dict(nperseg=2048, noverlap=1024, floor_band=[6.0, 12.0]),
    line=dict(ring=[0.06, 0.50]),
    centroid=dict(nperseg=512, noverlap=384, band=[0.0, 5.0], floor_band=[6.0, 12.0], rms_band=[0.2, 2.0],
                  B=2000, block_segments=4, seed=20261008),
    true_match_rel=0.05,
)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()

def jconv(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return [o.real, o.imag]
    raise TypeError(type(o))

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=jconv, ensure_ascii=False)

def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r

def poly_mask(poly, h, w):
    from matplotlib.path import Path
    yy, xx = np.mgrid[0:h, 0:w]
    return Path(np.asarray(poly, float)).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(h, w)

def std_ratio_silhouette(stdk, std0, R):
    h, w = stdk.shape
    s0 = std0[:h, :w]
    m = ndimage.uniform_filter(np.log10((stdk + R["sil_eps"]) / (s0 + R["sil_eps"])), R["sil_smooth"]) > R["sil_thr"]
    lab, nl = ndimage.label(m)
    if nl:
        sizes = ndimage.sum(m, lab, range(1, nl + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_closing(m, disk(R["closing_r"]))
    return ndimage.binary_fill_holes(m)

def convex_hull_mask(m):
    from scipy.spatial import ConvexHull
    yy, xx = np.nonzero(m)
    if len(xx) < 10:
        return m.copy()
    pts = np.c_[xx, yy].astype(float)
    hull = ConvexHull(pts)
    return poly_mask(pts[hull.vertices], *m.shape)

def patch_frac(mask, ps, ny, nx):
    return mask[:ny * ps, :nx * ps].reshape(ny, ps, nx, ps).mean(axis=(1, 3)).ravel()

def region_patches(z, sil, R):
    ps, ny, nx = int(z["ps"]), int(z["ny"]), int(z["nx"])
    fab = ndimage.binary_erosion(sil, disk(R["E"]))
    exc = ndimage.binary_dilation(sil, disk(R["D"]))
    fab_ids = np.nonzero(patch_frac(fab, ps, ny, nx) >= R["fab_frac_min"])[0]
    bg_ids = np.nonzero((patch_frac(exc, ps, ny, nx) == 0) & (np.asarray(z["psat"]) < R["sat_max"]))[0]
    return fab_ids, bg_ids

def channel_dirs(z, sel, R):
    keep = np.asarray(z["keep"])
    npatch = int(z["ny"]) * int(z["nx"])
    pos = -np.ones(npatch, int)
    pos[keep] = np.arange(len(keep))
    sel = np.asarray(sel, int)
    sel = sel[pos[sel] >= 0]
    Sxx, Syy, Sxy = (np.asarray(z[k])[sel] for k in ("Sxx", "Syy", "Sxy"))
    M = np.empty((len(sel), 2, 2))
    M[:, 0, 0] = Sxx; M[:, 1, 1] = Syy; M[:, 0, 1] = Sxy; M[:, 1, 0] = Sxy
    ev, evec = np.linalg.eigh(M)
    lmin, lmax = ev[:, 0], ev[:, 1]
    strong = lmax >= R["lam_min"]
    weak = strong & (lmin >= R["lam_min"]) & (lmax / np.maximum(lmin, 1e-9) <= R["lam_ratio_max"])
    rows = np.r_[pos[sel[strong]], pos[sel[weak]]]
    dirs = np.r_[evec[strong, :, 1], evec[weak, :, 0]]
    pids = np.r_[sel[strong], sel[weak]]
    return rows, dirs, pids

def channel_matrix(z, sel, R):
    rows, dirs, pids = channel_dirs(z, sel, R)
    d = np.asarray(z["d"])
    X = np.einsum("tki,ki->tk", d[:, rows, :].astype(np.float64), dirs)
    return X, pids, dirs

def dog(img, s):
    img = np.asarray(img, np.float64)
    return ndimage.gaussian_filter(img, s[0]) - ndimage.gaussian_filter(img, s[1])

def phase_corr_shift(a, b):
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    Rm = B * np.conj(A)
    Rm /= np.abs(Rm) + 1e-12
    r = np.fft.ifft2(Rm).real
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)

    def sub(c, n, axis):
        if axis == 0:
            ym, y0, yp = r[(c - 1) % n, ix], r[c, ix], r[(c + 1) % n, ix]
        else:
            ym, y0, yp = r[iy, (c - 1) % n], r[iy, c], r[iy, (c + 1) % n]
        den = ym - 2 * y0 + yp
        off = 0.5 * (ym - yp) / den if den != 0 else 0.0
        v = c + off
        return v - n if v > n / 2 else v
    return float(sub(iy, h, 0)), float(sub(ix, w, 1)), float(r.max())

def ncc(a, b, m):
    a = a[m]; b = b[m]
    a = a - a.mean(); b = b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))

def masked_shift_search(a, b, m, smax):
    h, w = a.shape

    def score(dy, dx):
        ys = slice(max(0, -dy), min(h, h - dy)); xs = slice(max(0, -dx), min(w, w - dx))
        yb = slice(max(0, dy), min(h, h + dy)); xb = slice(max(0, dx), min(w, w + dx))
        return ncc(a[ys, xs], b[yb, xb], m[ys, xs])
    sh = np.arange(-smax, smax + 1)
    sc = np.array([[score(int(y), int(x)) for x in sh] for y in sh])
    iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)

    def par(v, c):
        if 0 < c < len(v) - 1:
            den = v[c - 1] - 2 * v[c] + v[c + 1]
            return 0.5 * (v[c - 1] - v[c + 1]) / den if den != 0 else 0.0
        return 0.0
    return float(sh[iy] + par(sc[:, ix], iy)), float(sh[ix] + par(sc[iy, :], ix)), float(sc[iy, ix])

def roi_check(mean_long, mean_short, quad, std_long, std0, S):
    R, Q = S["region"], S["roi"]
    h, w = mean_short.shape
    a, b = dog(mean_short, Q["dog_sigma"]), dog(mean_long, Q["dog_sigma"])
    qm = poly_mask(quad, h, w)
    qm_in = ndimage.binary_erosion(qm, disk(R["E"]))
    bgm = ~ndimage.binary_dilation(qm, disk(R["D"]))

    dy, dx, peak = masked_shift_search(a, b, bgm, Q["search_px"])
    b_al = ndimage.shift(b, (-dy, -dx), order=1, mode="nearest")
    ncc_bg = ncc(a, b_al, bgm)
    align_ok = ncc_bg >= Q["ncc_bg_min"]
    if not align_ok:
        dy, dx = 0.0, 0.0
        b_al = b
    ncc_fab = ncc(a, b_al, qm_in)
    ncc_fab_raw = ncc(a, b, qm_in)
    shift = float(np.hypot(dy, dx))
    quad_long = [[float(x + dx), float(y + dy)] for x, y in quad]
    std0_al = ndimage.shift(np.asarray(std0, np.float64), (dy, dx), order=1, mode="nearest")
    auto = std_ratio_silhouette(np.asarray(std_long, np.float64), std0_al, R)
    reuse = (shift <= Q["max_shift_px"]) and (ncc_fab >= Q["ncc_fab_min"])
    if reuse:
        sil = auto | poly_mask(quad_long, h, w)
        mode = "REUSE"
    else:
        sil = convex_hull_mask(auto)
        mode = "AUTO"
    return dict(mode=mode, align_ok=bool(align_ok), shift_dy=dy, shift_dx=dx, shift_px=shift, pc_peak=peak,
                ncc_fab=ncc_fab, ncc_fab_unaligned=ncc_fab_raw, ncc_bg=ncc_bg, quad_long=quad_long,
                auto_sil_frac=float(auto.mean()), sil_frac=float(sil.mean())), sil

def band_series(X, fs, B, trim_s):
    X = signal.detrend(np.asarray(X, np.float64), axis=0, type="linear")
    h = signal.firwin(B["fir_taps"], B["fir_cut"], fs=fs, window=("kaiser", B["kaiser_beta"]))
    Xf = signal.oaconvolve(X, h[:, None], mode="same", axes=0)
    nt = max(int(round(trim_s * fs)), len(h) // 2)
    Xd = Xf[nt:X.shape[0] - nt:B["decim"]]
    fs_d = fs / B["decim"]
    sos = signal.butter(B["hp_order"], B["hp_hz"], "highpass", fs=fs_d, output="sos")
    Xd = signal.sosfiltfilt(sos, Xd, axis=0)
    return Xd - Xd.mean(0), fs_d

def pca(Xd, k):
    U, s, Vt = np.linalg.svd(Xd, full_matrices=False)
    evr = s ** 2 / np.sum(s ** 2)
    return U[:, :k] * s[:k], dict(evr=evr[:k], evr_cum=float(np.sum(evr[:k])), n_channels=int(Xd.shape[1]))

def correlations(Y, nlag):
    N = Y.shape[0]
    return np.stack([Y[k:].T @ Y[:N - k] / (N - k) for k in range(nlag)])

def lag_cumsums(Y, nlag):
    N, l = Y.shape
    cs = np.zeros((nlag, N + 1, l, l))
    for k in range(nlag):
        P = np.einsum("ti,tj->tij", Y[k:], Y[:N - k])
        cs[k, 1:N - k + 1] = np.cumsum(P, axis=0)
        cs[k, N - k + 1:] = cs[k, N - k]
    return cs

def boot_correlations(cs, L, starts, N):
    nlag = cs.shape[0]
    R = np.zeros((nlag,) + cs.shape[2:])
    for k in range(nlag):
        e = np.minimum(starts + L, N - k)
        s = np.minimum(starts, e)
        R[k] = (cs[k, e] - cs[k, s]).sum(0) / max(int(np.sum(e - s)), 1)
    return R

def ssi_from_R(R, fs, i, orders):
    l = R.shape[1]
    T = np.zeros((i * l, i * l))
    for p in range(i):
        for q in range(i):
            T[p * l:(p + 1) * l, q * l:(q + 1) * l] = R[i + p - q]
    U, s, _ = np.linalg.svd(T)
    out = []
    for n in orders:
        O = U[:, :n] * np.sqrt(s[:n])
        A = np.linalg.lstsq(O[:-l], O[l:], rcond=None)[0]
        lam, psi = np.linalg.eig(A)
        keep = np.imag(lam) > 1e-12
        lam, psi = lam[keep], psi[:, keep]
        sc = np.log(lam) * fs
        f = np.abs(sc) / (2 * np.pi)
        z = -np.real(sc) / np.abs(sc)
        out.append(dict(n=n, f=f, z=z, phi=O[:l] @ psi))
    return out, s

def mac(a, b):
    a = np.asarray(a); b = np.asarray(b)
    den = np.real(np.vdot(a, a)) * np.real(np.vdot(b, b))
    return float(np.abs(np.vdot(a, b)) ** 2 / den) if den > 0 else 0.0

def mac_matrix(A, B):
    num = np.abs(A.conj().T @ B) ** 2
    den = np.outer(np.sum(np.abs(A) ** 2, 0), np.sum(np.abs(B) ** 2, 0))
    return num / np.maximum(den, 1e-300)

def stabilise(pl, st):
    for j, P in enumerate(pl):
        P["stable"] = np.zeros(P["f"].size, bool)
        if j == 0 or P["f"].size == 0 or pl[j - 1]["f"].size == 0:
            continue
        Q = pl[j - 1]
        df = np.abs(P["f"][:, None] - Q["f"][None, :]) / P["f"][:, None]
        dz = np.abs(P["z"][:, None] - Q["z"][None, :]) / np.maximum(np.abs(P["z"][:, None]), 1e-12)
        M = mac_matrix(P["phi"], Q["phi"])
        P["stable"] = ((df < st["df"]) & (dz < st["dz"]) & (M > st["mac"])).any(1)
    return pl

def cluster(pl, lo, hi, S, min_orders):
    rows = []
    for P in pl:
        for a in np.flatnonzero(P["stable"]):
            f, z = P["f"][a], P["z"][a]
            if lo <= f <= hi and 0 < z <= S["zeta_max"]:
                rows.append((float(f), float(z), int(P["n"]), P["phi"][:, a]))
    if not rows:
        return []
    rows.sort(key=lambda r: r[0])
    groups, cur = [], [rows[0]]
    for r in rows[1:]:
        if (r[0] - cur[-1][0]) / cur[-1][0] < S["clust_gap"]:
            cur.append(r)
        else:
            groups.append(cur); cur = [r]
    groups.append(cur)
    out = []
    for g in groups:
        fmed = np.median([r[0] for r in g])
        best = {}
        for r in g:
            if r[2] not in best or abs(r[0] - fmed) < abs(best[r[2]][0] - fmed):
                best[r[2]] = r
        g2 = list(best.values())
        if len(g2) < min_orders:
            continue
        fa = np.array([r[0] for r in g2]); za = np.array([r[1] for r in g2])
        top = max(g2, key=lambda r: r[2])
        out.append(dict(f=float(np.median(fa)), z=float(np.median(za)), n_orders=len(g2),
                        orders=sorted(best), f_spread=float(np.ptp(fa) / np.median(fa)), phi=top[3]))
    return out

def boot_L(N, fs_d, S):
    L = int(round(S["boot"]["block_s"] * fs_d))
    L = min(L, int(np.floor(N / S["boot"]["min_blocks"])))
    nb = int(np.ceil(N / L))
    return L, nb

def bootstrap(Y, fs_d, B, ref, S, seed):
    i = B["i_block"]
    nlag = 2 * i
    N = Y.shape[0]
    L, nb = boot_L(N, fs_d, S)
    cs = lag_cumsums(Y, nlag)
    rng = np.random.default_rng(seed)
    nB = S["boot"]["B"]
    nr = len(ref)
    fr = np.full((nB, nr), np.nan); zr = np.full((nB, nr), np.nan)
    nrr = np.zeros((nB, nr), int); mr = np.zeros((nB, nr))
    for b in range(nB):
        starts = rng.integers(0, N - L + 1, size=nb)
        R = boot_correlations(cs, L, starts, N)
        pl, _ = ssi_from_R(R, fs_d, i, B["orders"])
        cl = cluster(stabilise(pl, S["stab"]), B["clust_lo"], B["clust_hi"], S, S["cand_min_orders"])
        if not cl or not nr:
            continue
        fc = np.array([c["f"] for c in cl]); nc = np.array([c["n_orders"] for c in cl])
        for j, rc in enumerate(ref):
            rel = np.abs(fc - rc["f"]) / rc["f"]
            ok = np.flatnonzero(rel <= S["boot"]["match_tol"])
            if ok.size == 0:
                continue
            a = ok[np.lexsort((rel[ok], -nc[ok]))[0]]
            fr[b, j] = cl[a]["f"]; zr[b, j] = cl[a]["z"]; nrr[b, j] = cl[a]["n_orders"]
            mr[b, j] = mac(cl[a]["phi"], rc["phi"])
    return dict(f=fr, z=zr, n=nrr, mac=mr, L=L, nb=nb)

def boot_summary(bt, j, f_ref, m, mac_t):
    ok = (bt["n"][:, j] >= m) & (bt["mac"][:, j] >= mac_t) & np.isfinite(bt["f"][:, j])
    frac = float(ok.mean())
    if ok.sum() >= 5:
        fci = np.percentile(bt["f"][ok, j], [2.5, 97.5]); zci = np.percentile(bt["z"][ok, j], [2.5, 97.5])
        ci_rel = float((fci[1] - fci[0]) / f_ref)
    else:
        fci = zci = np.array([np.nan, np.nan]); ci_rel = np.inf
    return frac, ci_rel, [float(x) for x in fci], [float(x) for x in zci]

def fdd(Y, fs_d, B):
    f, _, Z = signal.stft(Y.T, fs=fs_d, window="hann", nperseg=B["fdd_nperseg"], noverlap=B["fdd_noverlap"],
                          detrend="linear", boundary=None, padded=False)
    G = np.einsum("ifs,jfs->fij", Z, np.conj(Z)) / Z.shape[2]
    w, v = np.linalg.eigh(G)
    return f, np.maximum(w[:, -1], 1e-300), v[:, :, -1], int(Z.shape[2])

def fdd_peaks(f, s1, B, S):
    df = f[1] - f[0]
    wl = 2 * int(round(S["fdd"]["wlen_hz"] / df)) + 1
    db = 10 * np.log10(s1)
    pk, pr = signal.find_peaks(db, prominence=0.0, wlen=wl)
    return pk, pr["prominences"]

def fdd_match(fc, phi, f, u1, pk, prom, S):
    df = f[1] - f[0]
    tol = max(S["fdd"]["tol_rel"] * fc, S["fdd"]["tol_bins"] * df)
    ok = np.flatnonzero(np.abs(f[pk] - fc) <= tol)
    if ok.size == 0:
        return dict(fdd_f=np.nan, fdd_prom_db=0.0, fdd_mac=0.0)
    a = ok[int(np.argmax(prom[ok]))]
    return dict(fdd_f=float(f[pk[a]]), fdd_prom_db=float(prom[a]), fdd_mac=mac(u1[pk[a]], phi))

def mean_psd(X, fs, S):
    P = S["psd"]
    f, Pxx = signal.welch(X, fs=fs, window="hann", nperseg=P["nperseg"], noverlap=P["noverlap"],
                          detrend="linear", axis=0)
    Pm = Pxx.mean(1)
    fb = (f >= P["floor_band"][0]) & (f <= P["floor_band"][1])
    return f, Pm, float(np.median(Pm[fb]))

def value_near(f, P, fq, nb=1):
    i = int(np.argmin(np.abs(f - fq)))
    return float(np.max(P[max(i - nb, 0):i + nb + 1]))

def line_ratio(f, P, fq, ring):
    ringm = (np.abs(f - fq) > ring[0]) & (np.abs(f - fq) < ring[1])
    return value_near(f, P, fq) / float(np.median(P[ringm]))

def analyse_region(X, fs, S, seed, bands=("low", "high"), keep_diag=False):
    out = dict(n_channels=int(X.shape[1]), n_frames=int(X.shape[0]), fs=fs, bands={})
    fP, Pm, floor = mean_psd(X, fs, S)
    out["floor_px2_per_hz"] = floor
    if keep_diag:
        out["_psd"] = (fP, Pm)
    for bi, bn in enumerate(bands):
        B = S["bands"][bn]
        Xd, fs_d = band_series(X, fs, B, S["trim_s"])
        Y, pinfo = pca(Xd, B["k_pca"])
        i = B["i_block"]
        R = correlations(Y, 2 * i)
        pl, sv = ssi_from_R(R, fs_d, i, B["orders"])
        pl = stabilise(pl, S["stab"])
        cl = cluster(pl, B["clust_lo"], B["clust_hi"], S, S["cand_min_orders"])
        bt = bootstrap(Y, fs_d, B, cl, S, seed + 1000 * bi)
        ff, s1, u1, nseg = fdd(Y, fs_d, B)
        pk, prom = fdd_peaks(ff, s1, B, S)
        cands = []
        for j, c in enumerate(cl):
            d = dict(band=bn, f=c["f"], z=c["z"], n_orders=c["n_orders"], f_spread=c["f_spread"],
                     orders=c["orders"], phi=c["phi"])
            grid = {}
            for m in S["boot"]["m_grid"]:
                for mt in S["boot"]["mac_grid"]:
                    fr, cr, fci, zci = boot_summary(bt, j, c["f"], m, mt)
                    grid[f"{m}_{mt}"] = (fr, cr, fci, zci)
            d["boot"] = grid
            d.update(fdd_match(c["f"], c["phi"], ff, u1, pk, prom, S))
            d["floor_snr"] = value_near(fP, Pm, c["f"]) / floor
            cands.append(d)
        bo = dict(fs_d=fs_d, n_samples=int(Y.shape[0]), pca=pinfo, boot_L=bt["L"], boot_nblocks=bt["nb"],
                  fdd_nseg=nseg, fdd_df=float(ff[1] - ff[0]), cands=cands)
        if keep_diag:
            bo["_diag"] = dict(polelist=pl, fdd=(ff, s1, pk, prom), boot=bt)
        out["bands"][bn] = bo
    return out

def boot_key(A):
    return f"{A['min_orders']}_{A['boot_mac']}"

def accept_core(c, A, S):
    B = S["bands"][c["band"]]
    fails = []
    if not (B["f_lo"] <= c["f"] < B["f_hi"] or (c["band"] == "high" and c["f"] == B["f_hi"])):
        fails.append("A1_band")
    if c["n_orders"] < A["min_orders"]:
        fails.append("A2_orders")
    if not (0 < c["z"] <= A["zeta_max"]):
        fails.append("A5_zeta")
    fr, cr, fci, zci = c["boot"][boot_key(A)]
    if fr < A["boot_frac"]:
        fails.append("A3_boot_frac")
    if not (cr <= A["ci_rel_width"]):
        fails.append("A4_ci_width")
    if c["fdd_prom_db"] < A["fdd_prom_db"] or c["fdd_mac"] < A["fdd_mac"]:
        fails.append("A6_fdd")
    return len(fails) == 0, fails, dict(boot_frac=fr, ci_rel=cr, f_ci=fci, z_ci=zci)

def centroid_stats(X, fs, S, seed=None):
    C = S["centroid"]
    f, _, Z = signal.stft(X.T, fs=fs, window="hann", nperseg=C["nperseg"], noverlap=C["noverlap"],
                          detrend="linear", boundary=None, padded=False)
    seg = (np.abs(Z) ** 2).mean(0)
    nseg = seg.shape[1]
    b = (f > C["band"][0]) & (f <= C["band"][1])
    fb = (f >= C["floor_band"][0]) & (f <= C["floor_band"][1])
    rb = (f >= C["rms_band"][0]) & (f <= C["rms_band"][1])
    win = signal.get_window("hann", C["nperseg"])

    scale = 2.0 * np.sum(win) ** 2 / (fs * np.sum(win ** 2))
    df = f[1] - f[0]

    def stats(P):
        P = P * scale
        fl = float(np.median(P[fb]))
        Ps = np.maximum(P - fl, 0)
        raw = float(np.sum(f[b] * P[b]) / np.sum(P[b]))
        sub = float(np.sum(f[b] * Ps[b]) / np.sum(Ps[b])) if np.sum(Ps[b]) > 0 else np.nan
        share = float(fl * b.sum() / np.sum(P[b]))
        flat = float(np.median(P[(f >= 2) & (f <= 5)]) / fl)
        rms = float(np.sqrt(np.sum(Ps[rb]) * df))
        return dict(centroid_floor_subtracted=sub, centroid_raw=raw, floor=fl, floor_share_0_5=share,
                    flatness_2_5_over_6_12=flat, rms_0p2_2_px=rms)
    point = stats(seg.mean(1))
    rng = np.random.default_rng(C["seed"] if seed is None else seed)
    L = C["block_segments"]
    nb = int(np.ceil(nseg / L))
    reps = {k: [] for k in point}
    for _ in range(C["B"]):
        st = rng.integers(0, nseg - L + 1, size=nb)
        idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:nseg]
        s = stats(seg[:, idx].mean(1))
        for k in s:
            reps[k].append(s[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in reps.items()}
    return dict(point=point, ci95=ci, n_segments=nseg, segment_s=C["nperseg"] / fs, B=C["B"], block_segments=L)
