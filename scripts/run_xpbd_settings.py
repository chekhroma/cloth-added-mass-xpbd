# XPBD swinging frequencies across four game quality settings
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xpbd.params import Kappa, Material
from xpbd.mesh import hanging_sheet
from xpbd.solver import XPBDSolver

PRESETS = {
    "30Hz_1x2_5cm": (1 / 30, 1, 2, 0.05),
    "60Hz_1x4_2.5cm": (1 / 60, 1, 4, 0.025),
    "60Hz_4x2_2.5cm": (1 / 60, 4, 2, 0.025),
    "60Hz_8x16_2.5cm": (1 / 60, 8, 16, 0.025),
}
W, L = 0.425, 0.6

def measure_freq(t, z):
    z = z - z.mean()
    s = np.sign(z)
    idx = np.where(s[1:] * s[:-1] < 0)[0]
    cross = t[idx] - z[idx] * (t[idx + 1] - t[idx]) / (z[idx + 1] - z[idx])
    return float((len(cross) - 1) / 2.0 / (cross[-1] - cross[0]))

rows = []
for preset, (dt, ns, ni, edge) in PRESETS.items():
    WW = round(W / edge) * edge if edge == 0.025 else 0.4
    sc = hanging_sheet(W=WW, L=L, h=edge, pattern="alternate", hinge_weights="isotropic")
    bot = int(np.argmin(sc.v0[:, 1] * 1e3 + np.abs(sc.v0[:, 0] - sc.v0[:, 0].mean())))
    for w in (0.1042, 0.1804, 0.3046):
        res = {}
        for tag, mu in (("no_air", 0.0), ("air", 0.4 * 1.2 * np.sqrt(WW * L))):
            mat = Material(w=w, mu=mu, c=0.02, tension_only=True)
            sv = XPBDSolver(sc, Kappa(dt, ns, ni), mat)
            sv.settle(6000)
            x0, _ = sv.state()
            v = np.zeros_like(x0)
            v[~sc.pinned, 2] = 0.05
            sv.set_state(x0, v)
            n = int(12 / dt)
            hist, _ = sv.ringdown(n, [bot])
            res[tag] = measure_freq(np.arange(n + 1) * dt, hist[:, 0, 2].astype(float))
            res["s"] = float(mat.s)
            res["mu"] = float(mu)
        row = {
            "preset": preset, "w": w,
            "f_no_air": res["no_air"], "f_air": res["air"],
            "ratio": res["air"] / res["no_air"], "sqrt_s": float(np.sqrt(res["s"])), "mu": res["mu"],
        }
        rows.append(row)
        print(f"{preset:16s} w={w:.4f} f0={row['f_no_air']:.3f} Hz  f_air={row['f_air']:.3f} Hz  ratio={row['ratio']:.3f} (sqrt_s={row['sqrt_s']:.3f})")

out = ROOT / "results" / "d02_xpbd_demo_reproduced.json"
json.dump(rows, open(out, "w", encoding="utf-8"), indent=2)
print(f"Wrote {out}")
