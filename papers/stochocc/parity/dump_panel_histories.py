"""
Dump the halo histories of Stochastic_Occupation's multi-panel set (analysis/panel_run.py) for the Ashvini comparison.

Run in an environment that has camb, from the Stochastic_Occupation repository root:
    DATA_DIR=data/stellar_lifetimes PYTHONPATH=src:analysis:<foraois>/src python dump_panel_histories.py panel_histories.npz \
        [--zobs 15,10,5] [--mass-index 2,6,10,14] [--trees 4]

The trees are those of panel_run.py: anchored at z_obs with mass 5e5 * 1.4663**k at that redshift, tree seed 10000 + i, resolution 1e4 Msun.
For each tree and gate (H2: M_h >= 7e5 Msun; HI: T_vir >= 1e4 K) it writes, from the crossing to z_obs (2001 evenly spaced times, or with
--native the nodes of the tree itself, which keep each merger a near-step; resampling spreads a merger over a 1 Myr-wide ramp, which changes
the gas supplied under reionisation by tens of percent):
    z_<key>_<gate>, M_<key>_<gate>, meta_<key>_<gate> = [z_cross, M_h_cross, t_cross_Gyr_stochocc]
with key = '<z_obs>_<M0:.4g>_<seed>'. A gate that is never crossed (or crossed within 0.5 Myr of z_obs) is left out.
"""
import argparse
import sys

import numpy as np

sys.path[:0] = ["src", "analysis"]
from common import setup, build_tree, PCHTables, CONFIG_PATH, HaloTrajectory, cooling_crossing   # noqa: E402
from stochocc.matching import mass_crossing                                                       # noqa: E402
from stochocc import units as U                                                                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--zobs", default="15,10,5")
ap.add_argument("--mass-index", default="2,6,10,14")
ap.add_argument("--trees", type=int, default=4)
ap.add_argument("--native", action="store_true", help="write the tree's own nodes (mergers stay sharp) instead of 2001 evenly spaced times")
a = ap.parse_args()

MFACTOR, M_RES, MG = 1.4663, 1e4, 7e5
cosmo, ctime, _ = setup()
tab = PCHTables.from_config(CONFIG_PATH, z_max=45.0, M_res=M_RES)
out, keys = {}, []
for z_obs in [float(x) for x in a.zobs.split(",")]:
    for k in [int(x) for x in a.mass_index.split(",")]:
        M0 = 5e5 * MFACTOR ** k
        for i in range(a.trees):
            seed = 10000 + i
            key = f"{z_obs}_{M0:.4g}_{seed}"
            tree = build_tree(tab, M0, seed=seed, M_res=M_RES, z0=z_obs)
            traj = HaloTrajectory(tree, 0, cosmo, ctime)
            got = False
            for gate, cr in (("H2", mass_crossing(traj, MG)), ("HI", cooling_crossing(traj, T_thresh=1e4))):
                if cr is None or cr["t_cross"] >= traj.t_max - 0.5 * U.MYR:
                    continue
                if a.native:
                    zz, MM = tree.branch_points(0)           # z increasing (backwards in time); Msun/h
                    keep = zz < cr["z_cross"]
                    out[f"z_{key}_{gate}"] = np.concatenate(([cr["z_cross"]], zz[keep][::-1]))
                    out[f"M_{key}_{gate}"] = np.concatenate(([cr["M_h_cross"]], MM[keep][::-1] / cosmo.h))
                else:
                    t = np.linspace(cr["t_cross"], traj.t_max, 2001)
                    out[f"z_{key}_{gate}"] = np.array([traj.z_at_t(x) for x in t])
                    out[f"M_{key}_{gate}"] = np.array([traj.mass_msun_at_t(x) for x in t])
                out[f"meta_{key}_{gate}"] = np.array([cr["z_cross"], cr["M_h_cross"], cr["t_cross"] / (1e9 * 365.25 * 86400.0)])   # Gyr in Julian years, stochocc's unit (Ashvini is not installed where this runs)
                got = True
            if got:
                keys.append(key); out[f"M0_{key}"] = M0        # the exact mass: the key holds only 4 digits
            print(key, "ok" if got else "no crossing", flush=True)
out["keys"] = np.array(keys)
np.savez(a.out, **out)
print(len(keys), "trees written to", a.out)
