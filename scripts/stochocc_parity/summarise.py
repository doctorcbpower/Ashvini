"""
Summarise preset comparisons: for each PRESET, read A_<preset>.json (ashvini_side.py) and S_<preset>.json (stochocc_side.py) from DIR.

    python scripts/stochocc_parity/summarise.py DIR PRESET [PRESET ...]
Prints, over the histories, the range of the smooth-control ratio, the median Delta of each code, and the mean difference in Delta with its standard error.
"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
print(f"{'preset':14} {'n':>2} {'ctrl A/S':>16} {'med Delta S':>11} {'med Delta A':>11} {'mean diff (pp)':>15} {'z mean':>7} {'z rms':>6}  largest |diff| history")
for p in sys.argv[2:]:
    A, S = {}, {}                  # one file per preset, or one per (preset, history) from the array job
    for side, store in (("A", A), ("S", S)):
        for f in sorted(d.glob(f"{side}_{p}.json")) + sorted(d.glob(f"{side}_{p}_*.json")):
            store.update(json.load(open(f)))
    if not (A and S):
        print(f"{p:14} missing"); continue
    keys = sorted(set(A) & set(S))
    r, dS, dA, diff, se = [], [], [], [], []
    for k in keys:
        a, s = A[k], S[k]
        da, ds = a["mean"] / a["ctrl"] - 1, s["mean"] / s["ctrl"] - 1
        r.append(a["ctrl"] / s["ctrl"]); dS.append(ds); dA.append(da); diff.append(da - ds)
        se.append(np.hypot(a["std"] / a["ctrl"], s["std"] / s["ctrl"]) / np.sqrt(a["n"]))
    diff, se = np.array(diff), np.array(se); z = diff / se
    w = int(np.argmax(np.abs(z)))
    print(f"{p:14} {len(keys):2} {min(r):7.4f}..{max(r):.4f} {100*np.median(dS):10.2f}% {100*np.median(dA):10.2f}% "
          f"{100*diff.mean():7.2f} +-{100*np.sqrt((se**2).sum())/len(se):.2f} {z.mean():7.2f} {np.sqrt((z**2).mean()):6.2f}  {keys[w]} ({100*diff[w]:.1f} pp)")
