# Added air mass lookup helper for hanging-sheet simulations
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

CSV = Path(__file__).resolve().parent.parent / "results" / "mit_single.csv"

def load_table(path=CSV):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        out.setdefault((round(float(r["L"]), 3), round(float(r["c"]), 3)), []).append(
            {k: float(v) if v not in ("", "nan", "True", "False") else (np.nan if v in ("", "nan") else v == "True")
             for k, v in r.items()})
    for k in out:
        out[k].sort(key=lambda d: d["w"])
    return out

def mu_eff(w, L=0.781, c=0.02, mode=1, path=CSV):
    tab = load_table(path)
    key = (round(L, 3), round(c, 3))
    if key not in tab:
        raise KeyError(f"(L, c) = {key} not in {path.name}; nodes: {sorted(tab)}")
    rows = tab[key]
    ws = np.array([r["w"] for r in rows])
    mus = np.array([r[f"mu{mode}_eff_full"] for r in rows])
    ok = np.isfinite(mus)
    return float(np.interp(w, ws[ok], mus[ok]))

def model_row(w, L=0.781, c=0.02, path=CSV):
    rows = load_table(path)[(round(L, 3), round(c, 3))]
    return min(rows, key=lambda r: abs(r["w"] - w))
