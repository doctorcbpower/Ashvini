"""
Compare Ashvini's event integrator with Stochastic_Occupation on the halo histories of its production set.

    python papers/stochocc/parity/compare_cells.py HISTORIES.npz SEEDS EPS [--n 200] [--seed0 1000] [--match] [--stochocc-results DIR]

SEEDS and EPS are comma-separated (e.g. 4000,4001 and 0.1,0.5). For each cell it runs Ashvini's smooth control and N stochastic
realisations from the threshold crossing with the initial gas, with the settings that mean the same as the paper's (Salpeter 8-100 Msun,
Georgy+13 lifetimes at Z = 0.002, energy closure, 1e4 K threshold for star formation, f_b = 0.157, eps_ff = 0.05 in stochocc's
0.2047/H dynamical time). It prints the smooth-control ratio and the offset Delta = <M_star,stochastic> / M_star,smooth - 1 and, if the
stochocc results are given, the stored values. See docs/STOCHOCC_PARITY.md for what the comparison shows.

--match scales the threshold by the ratio of the two codes' T_vir at the crossing (the gate is a knife edge there).
Set DATA_DIR to Stochastic_Occupation/data/stellar_lifetimes if the lifetime tables are not cached.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path.home() / "MyCodes" / "Stochastic_Occupation" / "src"))

from ashvini.processes import halo as AH                          # noqa: E402
from ashvini import utils                               # noqa: E402
from ashvini.main import run_events                     # noqa: E402
from tests import stochocc_comparison as P             # noqa: E402

EPS_FF = 0.05 * 0.141 / 0.2047       # stochocc eps_ff = 0.05 with t_dyn = 0.2047/H;  Ashvini: efficiency / (0.141/H)
F_B = 0.157


def config(eps, T_vir_K):
    return P.base_config(**{"sn.delay_distribution": "stellar_lifetimes", "sn.m_sn_max": 100.0, "sn.lifetime_Z": 0.002,
                            "sf.efficiency": EPS_FF, "sn.wind_model": "energy", "sn.eps_fb": eps, "events.cooling_T_vir_K": T_vir_K})


def tvir_ratio(z, M):
    from stochocc import halo as SH
    cos = SH.Cosmology(H0_kms_mpc=67.556, OmegaM=0.3120456, OmegaLambda=1 - 0.3120456, h=0.67556, fb=F_B)
    return AH.T_vir_K(M, z) / SH.T_vir(M, z, cos, 200.0)


def cell(H, seed, eps, n, seed0, match):
    z, M, meta = H[f"z_{seed}"], H[f"M_{seed}"][None, :], H[f"meta_{seed}"]
    thr = 1.0e4 * (tvir_ratio(z[0], M[0, 0]) if match else 1.0)
    c = config(eps, thr)
    kw = dict(config=c, gas_mass0=float(meta[2]))
    ctrl = run_events(M, np.zeros_like(M), z, sampler="smooth", sampler_kwargs={"K": 200}, **kw)["stars_mass"][0, -1]
    st = np.array([run_events(M, np.zeros_like(M), z, sampler="stochastic", seed=seed0 + s, **kw)["stars_mass"][0, -1] for s in range(n)])
    return ctrl, st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("histories"); ap.add_argument("seeds"); ap.add_argument("eps")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--match", action="store_true"); ap.add_argument("--stochocc-results", default=None)
    a = ap.parse_args()
    utils.Omega_b = F_B * utils.Omega_m                 # the event integrator reads f_b from here when it is built
    H = np.load(a.histories)
    stored = {}
    if a.stochocc_results:
        for f in glob.glob(str(Path(a.stochocc_results) / "P1_main_s*.json")):
            stored.update(json.load(open(f)))
    print("seed  eps | Delta_A (SE) | sigma_rel_A | stored: ctrl A/S, Delta_S")
    for seed in (int(s) for s in a.seeds.split(",")):
        for eps in (float(e) for e in a.eps.split(",")):
            t0 = time.time()
            ctrl, st = cell(H, seed, eps, a.n, a.seed0, a.match)
            line = f"{seed} {eps:4} | {100 * (st.mean() / ctrl - 1):6.2f}% ({100 * st.std(ddof=1) / np.sqrt(a.n) / ctrl:.2f}) | {100 * st.std(ddof=1) / st.mean():5.2f}%"
            r = stored.get(f"{seed}_{eps}")
            if r:
                line += f" | {ctrl / r['ctrl']['M_star']:.4f}, {100 * (np.mean(r['stoch']['M_star']) / r['ctrl']['M_star'] - 1):6.2f}%"
            print(line + f"  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
