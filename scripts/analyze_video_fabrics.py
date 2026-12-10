# Reproduce Section 5.3, Fig. 4 and Table 2 statistics from per-fabric Visual Vibrometry tables
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def is_true(val):
    return str(val).strip().lower() == "true"


def fit_const(w, y):
    a = float(np.mean(y))
    return lambda v: np.full(np.shape(v), a)


def fit_pow(w, y):
    b, a = np.polyfit(np.log(w), y, 1)
    return lambda v: a + b * np.log(v)


def air_term(w, mu):
    return 0.5 * np.log(w / (w + mu))


def fit_air_free(w, y):
    def sse(lm):
        g = air_term(w, np.exp(lm))
        a = np.mean(y - g)
        return float(np.sum((y - g - a) ** 2))

    grid = np.linspace(np.log(1e-4), np.log(20.0), 400)
    idx = int(np.argmin([sse(x) for x in grid]))
    res = minimize_scalar(sse, bounds=(grid[max(idx - 1, 0)], grid[min(idx + 1, 399)]), method="bounded")
    mu = float(np.exp(res.x))
    a = float(np.mean(y - air_term(w, mu)))
    return lambda v: a + air_term(v, mu)


def fit_air_fixed(mu_fixed):
    def _fit(w, y):
        a = float(np.mean(y - air_term(w, mu_fixed)))
        return lambda v: a + air_term(v, mu_fixed)
    return _fit


def loo_errors(fit_fn, w, y):
    err = np.empty(len(y), dtype=float)
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        err[i] = y[i] - fit_fn(w[mask], y[mask])(w[i:i + 1])[0]
    return err


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def boot_geomean_ci(log_ratios, rng, n_boot=20000):
    vals = np.array([log_ratios[rng.integers(0, len(log_ratios), len(log_ratios))].mean() for _ in range(n_boot)])
    return float(np.exp(log_ratios.mean())), float(np.exp(np.quantile(vals, 0.025))), float(np.exp(np.quantile(vals, 0.975)))


def main():
    rng = np.random.default_rng(20261210)
    tab = read_csv(RES / "vv_canon_fabrics.csv")
    feat = read_csv(RES / "vv_pointgrey_fabrics.csv")
    hb = {int(r["fabric"]): r for r in read_csv(RES / "vv_apriori_predictions.csv")}
    vv = json.load(open(RES / "vv_summary.json", encoding="utf-8"))

    prim = [r for r in tab if is_true(r["in_primary"])]
    fab = np.array([int(r["fabric"]) for r in prim])
    w1 = np.array([float(r["w_gm2"]) for r in prim]) / 1000.0
    y1 = np.log([float(r["canon_centroid"]) for r in prim])

    pgr = [r for r in feat if r["cam"] != "canon" and is_true(r["in_pg_set"])]
    fab2 = np.array([int(r["fabric"]) for r in pgr])
    w2 = np.array([float(r["w_gm2"]) for r in pgr]) / 1000.0
    y2 = np.log([float(r["centroid_floor_subtracted"]) for r in pgr])

    pred_no_air = np.log([float(hb[f]["pred_no_air_hz"]) for f in fab])
    pred_white = np.log([float(hb[f]["centroid_pred_white_hz"]) for f in fab])
    pred_pink = np.log([float(hb[f]["centroid_pred_pink_hz"]) for f in fab])
    pred_red = np.log([float(hb[f]["centroid_pred_red_hz"]) for f in fab])

    gm0, lo0, hi0 = boot_geomean_ci(pred_no_air - y1, rng)
    gm1, lo1, hi1 = boot_geomean_ci(pred_white - y1, rng)
    print(f"=== Zero-fit centroid ratios (camera 1, n={len(fab)}) ===")
    print(f"  No added mass : {gm0:.2f} (95% CI {lo0:.2f} to {hi0:.2f}; range {np.exp((pred_no_air - y1).min()):.2f} to {np.exp((pred_no_air - y1).max()):.2f})")
    print(f"  Size rule white: {gm1:.2f} (95% CI {lo1:.2f} to {hi1:.2f}; range {np.exp((pred_white - y1).min()):.2f} to {np.exp((pred_white - y1).max()):.2f})")
    print(f"  Size rule pink : {np.exp((pred_pink - y1).mean()):.2f}")
    print(f"  Size rule red  : {np.exp((pred_red - y1).mean()):.2f}")

    mu_rule = 0.4 * 1.2 * np.sqrt(1.118 * 0.781)
    models = [
        ("constant", fit_const),
        ("weight_regression", fit_pow),
        ("air_mu_fitted", fit_air_free),
        ("air_mu_computed", fit_air_fixed(mu_rule)),
    ]
    print("\n=== Leave-one-fabric-out RMSE (natural-log units, Fig. 4b) ===")
    for label, ff, ww, yy in (
        ("camera 1 (all 24)", fab, w1, y1),
        ("camera 1 (no fab 25)", fab[fab != 25], w1[fab != 25], y1[fab != 25]),
        ("camera 2 (all 27)", fab2, w2, y2),
        ("camera 2 (no fab 25)", fab2[fab2 != 25], w2[fab2 != 25], y2[fab2 != 25]),
    ):
        errs = {name: loo_errors(fn, ww, yy) for name, fn in models}
        line = "  " + f"{label:22s}: " + "  ".join(f"{k}={rmse(v):.3f}" for k, v in errs.items())
        d = errs["weight_regression"] ** 2 - errs["air_mu_computed"] ** 2
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
        print(line + f" | dMSE 95% CI [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]")

    print("\n=== Five-minute recording lowest natural frequency ratios (Table 2) ===")
    for fid in ("1", "17", "30"):
        w_gm2 = vv["long_record_weights_gm2"][fid]
        r_no_air = vv["in_vacuo_f1_over_measured_pole"][fid][1]
        r_air_mid = float(np.mean(vv["long_record_pole_ratio_range_over_L"][fid]))
        print(f"  Fabric {fid:>2s} ({w_gm2:.0f} g/m^2): no_added_mass={r_no_air:.2f}, size_rule={r_air_mid:.2f}")


if __name__ == "__main__":
    main()
