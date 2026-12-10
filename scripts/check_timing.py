# GPU frame-time and active unilateral constraint diagnostic
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xpbd.env import init_warp
from xpbd.mesh import hanging_sheet
from xpbd.params import Kappa, Material
from xpbd.solver import XPBDSolver

wp = init_warp()
sc = hanging_sheet(W=0.425, L=0.6, h=0.025, pattern="alternate", hinge_weights="isotropic")
mk = lambda mu: XPBDSolver(sc, Kappa(1 / 60, 4, 2), Material(w=0.1042, mu=mu, c=0.02, tension_only=True, drag_cd=4.6))

def bench(sv, moving):
    times = []
    for _ in range(12):
        if moving:
            v = np.zeros_like(sc.v0)
            v[~sc.pinned, 2] = 1.0
            sv.set_state(sc.v0, v)
        wp.synchronize()
        t0 = time.perf_counter()
        sv.step_frames(100)
        wp.synchronize()
        times.append((time.perf_counter() - t0) * 10.0)
    return round(float(np.median(times)), 4)

a, b = mk(0.0), mk(0.24)
a.step_frames(100)
b.step_frames(100)
print("particles:", sc.n)
print("at rest  (ms/frame) no_air / size_rule:", bench(a, False), bench(b, False))
print("swinging (ms/frame) no_air / size_rule:", bench(a, True), bench(b, True))
for sv, tag in ((a, "no_air"), (b, "size_rule")):
    l = sv.lambdas.numpy()
    print(f"{tag:10s} active unilateral edge share: {float((l < 0).mean()) * 100:.1f}%")
