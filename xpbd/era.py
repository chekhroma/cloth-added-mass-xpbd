# Eigensystem realisation algorithm for free-decay ringdowns
from __future__ import annotations

import numpy as np

def era_free(Y, fs, orders=tuple(range(4, 61, 2)), p=None, q=None, stab=(0.002, 0.05, 0.99),
             flo=0.05, fhi=None, zmax=0.5, gap=0.01, min_orders=6):
    Y = np.asarray(Y, np.float64)
    N, l = Y.shape
    if p is None:
        p = max(4, min(200, (N // 2) // max(l, 1)))
    if q is None:
        q = N - p - 1
    q = min(q, N - p - 1)
    H0 = np.empty((p * l, q))
    H1 = np.empty((p * l, q))
    for i in range(p):
        H0[i * l:(i + 1) * l] = Y[i:i + q].T
        H1[i * l:(i + 1) * l] = Y[i + 1:i + 1 + q].T
    U, S, Vh = np.linalg.svd(H0, full_matrices=False)
    fhi = fhi if fhi is not None else 0.45 * fs
    pl = []
    for n in orders:
        if n > len(S) or S[n - 1] <= 0:
            continue
        Un, Sn, Vn = U[:, :n], S[:n], Vh[:n].T
        sh = 1.0 / np.sqrt(Sn)
        A = (sh[:, None] * (Un.T @ H1 @ Vn)) * sh[None, :]
        C = (Un * np.sqrt(Sn))[:l]
        lam, psi = np.linalg.eig(A)
        k = np.imag(lam) > 1e-12
        lam, psi = lam[k], psi[:, k]
        sc = np.log(lam) * fs
        f = np.abs(sc) / (2 * np.pi)
        z = -np.real(sc) / np.abs(sc)
        pl.append(dict(n=n, f=f, z=z, phi=C @ psi))
    for j, P in enumerate(pl):
        P["stable"] = np.zeros(P["f"].size, bool)
        if j == 0 or P["f"].size == 0 or pl[j - 1]["f"].size == 0:
            continue
        Q = pl[j - 1]
        dfm = np.abs(P["f"][:, None] - Q["f"][None, :]) / P["f"][:, None]
        dzm = np.abs(P["z"][:, None] - Q["z"][None, :]) / np.maximum(np.abs(P["z"][:, None]), 1e-12)
        num = np.abs(P["phi"].conj().T @ Q["phi"]) ** 2
        den = np.outer(np.sum(np.abs(P["phi"]) ** 2, 0), np.sum(np.abs(Q["phi"]) ** 2, 0))
        M = num / np.maximum(den, 1e-300)
        P["stable"] = ((dfm < stab[0]) & (dzm < stab[1]) & (M > stab[2])).any(1)
    rows = []
    for P in pl:
        for a in np.flatnonzero(P["stable"]):
            if flo <= P["f"][a] <= fhi and -zmax <= P["z"][a] <= zmax:
                rows.append((float(P["f"][a]), float(P["z"][a]), int(P["n"]), P["phi"][:, a]))
    rows.sort(key=lambda r: r[0])
    groups = []
    for r in rows:
        if groups and (r[0] - groups[-1][-1][0]) / groups[-1][-1][0] < gap:
            groups[-1].append(r)
        else:
            groups.append([r])
    clusters = []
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
        clusters.append(dict(f=float(np.median(fa)), z=float(np.median(za)), n_orders=len(g2),
                             f_iqr=[float(x) for x in np.percentile(fa, [25, 75])],
                             z_iqr=[float(x) for x in np.percentile(za, [25, 75])], shape=top[3]))
    return dict(clusters=clusters, sv=S[:80], p=p, q=q, orders=[P["n"] for P in pl], polelist=pl)

def era_fixed_order(Y, fs, n, p=None, q=None):
    r = era_free(Y, fs, orders=(n,), p=p, q=q, min_orders=1)
    P = r["polelist"][0]
    return P
