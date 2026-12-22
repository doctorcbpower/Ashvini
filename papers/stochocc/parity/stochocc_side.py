"""
Stochocc's side of a preset comparison: smooth control and N stochastic realisations with fresh baryon seeds, for every history of a preset.

Run in an environment with camb, from the Stochastic_Occupation root:
    DATA_DIR=data/stellar_lifetimes PYTHONPATH=src:analysis:<foraois>/src python stochocc_side.py PRESET EPS OUT.json [--n 100] [--seed0 9000]
PRESET is a key of analysis/prod.py PRESETS (main, main_Z014, scan_kroupa, scan_rei8, ...). Writes {"<seed>_<eps>": {ctrl, mean, std, n}}.
"""
import argparse
import json
import sys

import numpy as np

sys.path[:0] = ["src", "analysis"]
import common  # noqa: E402
import prod    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("preset"); ap.add_argument("eps"); ap.add_argument("out")
ap.add_argument("--only", default=None, help="comma-separated tree seeds to run (default: all)"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed0", type=int, default=9000)
a = ap.parse_args()
cosmo, ctime, tab = common.setup()
P = prod.PRESETS[a.preset]
out = {}
for seed in (s for s in P["seeds"]() if a.only is None or s in {int(x) for x in a.only.split(',')}):
    for eps in (float(e) for e in a.eps.split(",")):
        prod.BARYON_SEEDS = list(range(a.seed0 + 1000 * (seed - 4000) + 100000 * int(round(eps * 100)), a.seed0 + 1000 * (seed - 4000) + 100000 * int(round(eps * 100)) + a.n))   # own seeds per cell
        r = prod.one(P["cfg"], seed, eps, P["over"], tab, cosmo, ctime, n=a.n)
        ss = np.array(r["stoch"]["M_star"])
        out[f"{seed}_{eps}"] = dict(ctrl=r["ctrl"]["M_star"], mean=float(ss.mean()), std=float(ss.std(ddof=1)), n=a.n)
        print(a.preset, seed, eps, f"Delta {100 * (ss.mean() / r['ctrl']['M_star'] - 1):.2f}%", flush=True)
        json.dump(out, open(a.out, "w"))
