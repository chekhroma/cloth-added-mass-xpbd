# Compute added-mass coefficient across 13 panel shapes and 3 area weights
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airledger_model.coupled import HangingSheetModel, SheetSpec

SHAPES = [
    (1.118, 0.781), (0.42, 0.594), (0.297, 0.42), (0.594, 0.42), (0.42, 0.297),
    (0.5, 0.5), (1.0, 1.0), (0.5, 1.0), (1.0, 0.5), (0.4, 1.2),
    (1.5, 0.5), (0.2, 1.0), (0.1, 1.0),
]
WEIGHTS = (0.06, 0.20, 0.40)

rows = []
for W, L in SHAPES:
    model = HangingSheetModel(SheetSpec(W, L), c_min=0.01, panels_target=900)
    for w in WEIGHTS:
        fv = float(model.vacuum_1d(0.02, 1)[0])
        f = float(model.sway(model.solve(w, 0.02, n_per_class=14))["sway1"]["f"])
        mu = float(w * ((fv / f) ** 2 - 1.0))
        k = float(mu / (1.2 * np.sqrt(W * L)))
        rows.append({"W": W, "L": L, "aspect": W / L, "w": w, "mu": mu, "k": k})
    q = [r for r in rows if r["W"] == W and r["L"] == L]
    print(f"W={W:.3f} L={L:.3f} W/L={W/L:4.2f} mu(200)={q[1]['mu']:.3f} k=" + " ".join(f"{r['k']:.3f}" for r in q))

in_range = [r["k"] for r in rows if 1 / 3 - 1e-6 <= r["aspect"] <= 2 + 1e-6]
print(f"\nRule range (1/3 <= W/L <= 2, n={len(in_range)}): mean={np.mean(in_range):.4f}, median={np.median(in_range):.4f}, min={min(in_range):.4f}, max={max(in_range):.4f}")

out = ROOT / "results" / "d01_rule_reproduced.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump({"rule": rows}, open(out, "w", encoding="utf-8"), indent=2)
print(f"Wrote {out}")
