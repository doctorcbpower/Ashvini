"""
Ashvini's side of a preset comparison. PRESETS maps a stochocc preset to the Ashvini settings that mean the same.

    python scripts/stochocc_parity/ashvini_side.py HISTORIES.npz PRESET EPS OUT.json [--n 100] [--seed0 1000]  (the seeds of cell (history, eps) start at seed0 + 1000 (history - 4000) + 1e5 eps_percent)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_cells as C                                   # noqa: E402
from ashvini import utils                                   # noqa: E402
from ashvini.main import run_events                         # noqa: E402
from ashvini.processes.reionization import uv_suppression_equilibrium  # noqa: E402

NU_RATIO_KROUPA = 1.113196e-02 / 7.421780e-03               # scan_salp_nuK: eps_fb x nu_SN(kroupa) / nu_SN(salpeter)
# preset -> (Ashvini config changes, eps_fb scale, smooth-sampler kwargs, reionisation redshift or None, initial gas suppressed)
PRESETS = {
    "main": ({}, 1.0, {}, None, False),
    "main_Z014": ({"sn.lifetime_Z": 0.014}, 1.0, {}, None, False),
    "scan_kroupa": ({"sn.imf": "kroupa"}, 1.0, {}, None, False),
    "scan_chabrier": ({"sn.imf": "chabrier"}, 1.0, {}, None, False),
    "scan_salp_nuK": ({}, NU_RATIO_KROUPA, {}, None, False),
    "scan_wind0.5": ({"events.wind_delay_in_crossing_times": 0.5}, 1.0, {}, None, False),
    "scan_wind2.0": ({"events.wind_delay_in_crossing_times": 2.0}, 1.0, {}, None, False),
    "main_texp": ({"sn.lifetime_scale": 1.15}, 1.0, {}, None, False),
    "clipoff": ({"events.clip_reservoir": False}, 1.0, {}, None, False),
    "linear": ({"events.clip_reservoir": False, "events.linear_signed": True}, 1.0, {}, None, False),
    # k times more events, each 1/k the energy (stochocc: nu_SN x k, eps_fb / k)
    "scan_kscale2": ({"sn.event_size_factor": 1 / 2, "sn.E_SN_erg": 1e51 / 2}, 1.0, {}, None, False),
    "scan_kscale4": ({"sn.event_size_factor": 1 / 4, "sn.E_SN_erg": 1e51 / 4}, 1.0, {}, None, False),
    "scan_kscale8": ({"sn.event_size_factor": 1 / 8, "sn.E_SN_erg": 1e51 / 8}, 1.0, {}, None, False),
    "scan_rei10": ({}, 1.0, {}, 10.0, True),
    "scan_rei8": ({}, 1.0, {}, 8.0, True),
    "scan_rei6": ({}, 1.0, {}, 6.0, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("histories"); ap.add_argument("preset"); ap.add_argument("eps"); ap.add_argument("out")
    ap.add_argument("--only", default=None, help="comma-separated tree seeds to run (default: all)"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed0", type=int, default=1000)
    a = ap.parse_args()
    changes, escale, smooth_kw, z_rei, suppress_gas = PRESETS[a.preset]
    utils.Omega_b = C.F_B * utils.Omega_m
    H = np.load(a.histories)
    seeds = [int(s) for s in H["seeds"]]
    out = {}
    if a.only:
        seeds = [s for s in seeds if s in {int(x) for x in a.only.split(',')}]
    for seed in seeds:
        z, M, meta = H[f"z_{seed}"], H[f"M_{seed}"][None, :], H[f"meta_{seed}"]
        for eps in (float(e) for e in a.eps.split(",")):
            extra = dict(changes)
            if z_rei is not None:
                extra.update({"reion.UVB_enabled": True, "reion.z_reion": z_rei, "reion.gamma": 15.0, "reion.omega": 2.0})
            c = C.config(eps * escale, 1.0e4 * C.tvir_ratio(z[0], M[0, 0]))
            c = C.P.override(c, **extra) if extra else c
            Mg0 = float(meta[2])
            if suppress_gas:
                Mg0 *= float(uv_suppression_equilibrium(meta[0], meta[1], z_rei, 15.0, 2.0))
            kw = dict(config=c, gas_mass0=Mg0)
            cell_seed0 = a.seed0 + 1000 * (seed - 4000) + 100000 * int(round(eps * 100))   # every cell has its own seeds
            ctrl = run_events(M, np.zeros_like(M), z, sampler="smooth", sampler_kwargs={"K": 200, **smooth_kw}, **kw)["stars_mass"][0, -1]
            st = np.array([run_events(M, np.zeros_like(M), z, sampler="stochastic", seed=cell_seed0 + s, **kw)["stars_mass"][0, -1] for s in range(a.n)])
            out[f"{seed}_{eps}"] = dict(ctrl=float(ctrl), mean=float(st.mean()), std=float(st.std(ddof=1)), n=a.n)
            print(a.preset, seed, eps, f"Delta {100 * (st.mean() / ctrl - 1):.2f}%", flush=True)
            json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
