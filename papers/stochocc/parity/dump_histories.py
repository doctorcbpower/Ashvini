"""
Dump the halo histories of the Stochastic_Occupation production set (preset 'main') for the Ashvini comparison.

Run in an environment that has camb, from the Stochastic_Occupation repository root:
    DATA_DIR=data/stellar_lifetimes PYTHONPATH=src:analysis:<foraois>/src python dump_histories.py histories.npz
Writes, per tree seed s: t_s (s), z_s, M_s (Msun) from the threshold crossing to z = 5 (2001 points), and meta_s = [z_cross, M_h_cross, M_g0].
"""
import sys, json, numpy as np
sys.path[:0]=["src","analysis"]
from common import setup, history, PARAMS_BASE
cosmo, ctime, tab = setup()
d = json.load(open("results/P1_main_s0.json")); seeds=[]
import glob
for f in sorted(glob.glob("results/P1_main_s*.json")):
    seeds += sorted({int(k.split("_")[0]) for k in json.load(open(f))})
seeds = sorted(set(seeds)); out = {}
for s in seeds:
    traj, cross = history(tab, cosmo, ctime, s)
    t = np.linspace(cross["t_cross"], traj.t_max, 2001)
    z = np.array([traj.z_at_t(x) for x in t]); M = np.array([traj.mass_msun_at_t(x) for x in t])
    out[f"t_{s}"]=t; out[f"z_{s}"]=z; out[f"M_{s}"]=M
    out[f"meta_{s}"]=np.array([cross["z_cross"], cross["M_h_cross"], PARAMS_BASE["f_b"]*cross["M_h_cross"]])
out["seeds"]=np.array(seeds)
np.savez(sys.argv[1], **out); print(len(seeds), "histories", seeds)
