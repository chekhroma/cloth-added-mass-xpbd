# Vortex-lattice and Ritz-basis convergence check
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airledger_model.coupled import HangingSheetModel, SheetSpec, auto_lattice

SHAPES = [
    ("A2 (0.594 x 0.42 m)", 0.594, 0.42),
    ("A3 (0.42 x 0.297 m)", 0.42, 0.297),
    ("Curtain (1.118 x 0.781 m)", 1.118, 0.781),
    ("Square (1.0 x 1.0 m)", 1.0, 1.0),
    ("Tall (0.4 x 1.2 m)", 0.4, 1.2),
    ("Wide (1.5 x 0.5 m)", 1.5, 0.5),
    ("Slender (0.1 x 1.0 m)", 0.1, 1.0),
]
TARGETS = [225, 400, 900, 1600, 2500]

rows = []
for name, W, L in SHAPES:
    entry = {"name": name, "W": W, "L": L, "aspect": round(W / L, 4), "runs": []}
    for pt in TARGETS:
        model = HangingSheetModel(SheetSpec(W, L), c_min=0.01, panels_target=pt)
        Nx, Nz = auto_lattice(W, L, pt)
        nx, nz = int(Nx - 1), int(Nz - 1)
        fv = float(model.vacuum_1d(0.02, 1)[0])
        f = float(model.sway(model.solve(0.2, 0.02, n_per_class=14))["sway1"]["f"])
        mu = float(0.2 * ((fv / f) ** 2 - 1.0))
        k = float(mu / (1.2 * np.sqrt(W * L)))
        entry["runs"].append({
            "target": pt, "n_rings": nx * nz, "nx": nx, "nz": nz,
            "f0_hz": round(fv, 5), "f_hz": round(f, 5), "mu": round(mu, 5), "k": round(k, 5),
        })
    rows.append(entry)
    k900, k2500 = entry["runs"][2]["k"], entry["runs"][4]["k"]
    ks = "  ".join(f"{r['n_rings']:4d}:{r['k']:.4f}" for r in entry["runs"])
    print(f"{name:27s} | {ks} | 900->2500: {(k900 - k2500) / k2500 * 100:+.2f}%", flush=True)

ritz_check = []
for name, W, L in [("A2 (0.594 x 0.42 m)", 0.594, 0.42), ("Curtain (1.118 x 0.781 m)", 1.118, 0.781)]:
    pair = {"name": name}
    for tag, nz_modes in (("nz14", 14), ("nz22", 22)):
        m = HangingSheetModel(SheetSpec(W, L), c_min=0.01, panels_target=900, n_zmodes=nz_modes)
        fv = float(m.vacuum_1d(0.02, 1)[0])
        f = float(m.sway(m.solve(0.2, 0.02, n_per_class=14))["sway1"]["f"])
        mu = float(0.2 * ((fv / f) ** 2 - 1.0))
        pair[tag] = round(float(mu / (1.2 * np.sqrt(W * L))), 6)
    pair["rel_diff_pct"] = round((pair["nz14"] - pair["nz22"]) / pair["nz22"] * 100, 4)
    ritz_check.append(pair)
    print("Ritz check:", pair, flush=True)

out = ROOT / "results" / "d04_convergence_reproduced.json"
json.dump({"panel_convergence": rows, "ritz_check": ritz_check}, open(out, "w", encoding="utf-8"), indent=2)
print(f"Wrote {out}")
