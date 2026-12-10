# Summary statistics and Table 1 values from stored mocap replay results
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
d = json.load(open(ROOT / "results" / "m01_variants_it2.json", encoding="utf-8"))
dk = json.load(open(ROOT / "results" / "m01_kscan.json", encoding="utf-8"))

S = np.array(d["shared"])
R = d["records"]
mo = np.array([r["motion"] for r in R])
sm = np.array([r["sample"] for r in R])
Q = list(dict.fromkeys(sm))
rng = np.random.default_rng(5)

for m in ("shake", "twist"):
    z = mo == m
    diff = S[:, 0] - S[:, 1]
    boot = [np.median(np.concatenate([diff[z & (sm == q)] for q in rng.choice(Q, 8)])) for _ in range(10000)]
    print(f"=== {m.upper()} (n={int(z.sum())}) ===")
    print(f"  median error: drag_only={np.median(S[z, 0]):.3f}, size_rule={np.median(S[z, 1]):.3f}, published={np.median(S[z, 2]):.3f}")
    print(f"  median reduction (drag - rule): {np.median(diff[z]):.3f} (95% sample bootstrap CI: {np.quantile(boot, 0.025):.3f} to {np.quantile(boot, 0.975):.3f})")
    print(f"  improved recordings (rule < drag): {int((diff[z] > 0).sum())} / {int(z.sum())}")
    print(f"  improved recordings (publ < drag): {int(((S[z, 0] - S[z, 2]) > 0).sum())} / {int(z.sum())}")

print("\n=== Table 1 (per-sample mean shaking error and factor s) ===")
z = mo == "shake"
for q in Q:
    vals = S[z & (sm == q)].mean(0)
    s_rule = float(np.mean([r["s_rule"] for r in R if r["sample"] == q]))
    s_publ = float(np.mean([r["s_publ"] for r in R if r["sample"] == q and r["motion"] == "shake"]))
    print(f"  {q:14s} | drag={vals[0]:.2f}  rule={vals[1]:.2f}  publ={vals[2]:.2f} | s_rule={s_rule:.2f}  s_publ={s_publ:.2f}")

print("\n=== Selected leave-one-sample-out Cd values ===")
for k, v in d["pick"].items():
    print(f"  {k:14s}: drag_only={v[0]}, size_rule={v[1]}, published={v[2]}")

print("\n=== Twisting k-scan medians (shared Cd) and optimal-Cd means ===")
print("  medians:", dk["result"]["twist"]["median_shared"])
print("  min means over Cd:", [round(min(row), 3) for row in dk["result"]["twist"]["mean_by_Cd"]])
