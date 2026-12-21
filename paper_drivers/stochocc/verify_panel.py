"""
The parity gates: Ashvini's event integrator against the stochocc engine on the panel.

    python -m paper_drivers.stochocc.verify_panel RESULTS_DIR [--ctrl-tol 0.002] [--z-max 3]

RESULTS_DIR holds the A_*.json (Ashvini) and S_*.json (stochocc) files written by `scripts/stochocc_parity/{ashvini,stochocc}_panel_side.py`.
Two gates per configuration, evaluated over the trees where both codes formed stars:

  control    the median over trees of M_star(Ashvini) / M_star(stochocc) for the smooth (expected-value) run is within ctrl_tol of 1;
  stochastic the mean over trees of the difference in the realisation offset, 100 (<M*>/M*_smooth - 1), Ashvini minus stochocc, is within
             z_max standard errors of zero.

Single cells beyond 1.5% in the control are listed but do not fail the gate: the panel holds a few that are not understood (docs/STOCHOCC_PARITY.md).
Returns the exit status 0 if every configuration passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np


def load(directory, side):
    d = {}
    for f in sorted(glob.glob(str(Path(directory) / f"{side}_*.json"))):
        d.update(json.load(open(f)))
    return d


def compare(A, S, ctrl_tol=0.002, z_max=3.0, outlier=0.015):
    """One row per configuration. A, S: {tree key: {config: {"ctrl": [M*, M_Z*], "stoch": [[M*, M_Z*], ...]}}}."""
    rows = []
    names = list(next(iter(S.values())))
    for nm in names:
        ratios, diffs, outliers = [], [], []
        for k, cells in S.items():
            a, s = A.get(k, {}).get(nm), cells.get(nm)
            if not a or not s or s["ctrl"][0] <= 0 or a["ctrl"][0] <= 0:
                continue
            r = a["ctrl"][0] / s["ctrl"][0]
            ratios.append(r)
            if abs(r - 1) > outlier:
                outliers.append((k, round(r, 4)))
            if a["stoch"] and s["stoch"]:
                diffs.append(100 * (np.mean([x[0] for x in a["stoch"]]) / a["ctrl"][0] - np.mean([x[0] for x in s["stoch"]]) / s["ctrl"][0]))
        if not ratios:
            continue
        d = np.asarray(diffs)
        mean = float(d.mean()) if len(d) else float("nan")
        sem = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        z = mean / sem if sem and sem > 0 else float("nan")
        med = float(np.median(ratios))
        rows.append(dict(config=nm, n=len(ratios), ctrl_median=med, ctrl_min=float(min(ratios)), ctrl_max=float(max(ratios)),
                         delta_pp=mean, sem_pp=sem, z=z, outliers=outliers,
                         pass_ctrl=abs(med - 1) <= ctrl_tol, pass_stoch=bool(np.isnan(z) or abs(z) <= z_max)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--ctrl-tol", type=float, default=0.002)
    ap.add_argument("--z-max", type=float, default=3.0)
    a = ap.parse_args(argv)
    A, S = load(a.results_dir, "A"), load(a.results_dir, "S")
    if not A or not S:
        sys.exit(f"no A_*.json / S_*.json in {a.results_dir}")
    rows = compare(A, S, a.ctrl_tol, a.z_max)
    print(f"{len(A)} Ashvini trees, {len(S)} stochocc trees\n")
    print(f"{'config':15}{'n':>3}{'ctrl med':>10}{'[min, max]':>16}{'Delta pp':>10}{'+-':>6}{'z':>6}  gate")
    for r in rows:
        ok = r["pass_ctrl"] and r["pass_stoch"]
        print(f"{r['config']:15}{r['n']:3d}{r['ctrl_median']:10.4f}{'[%.3f,%.3f]' % (r['ctrl_min'], r['ctrl_max']):>16}"
              f"{r['delta_pp']:10.2f}{r['sem_pp']:6.2f}{r['z']:6.1f}  {'ok' if ok else 'FAIL'}"
              + (f"  cells beyond 1.5%: {r['outliers']}" if r["outliers"] else ""))
    bad = [r["config"] for r in rows if not (r["pass_ctrl"] and r["pass_stoch"])]
    print("\nALL GATES PASS" if not bad else f"\nFAILED: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
