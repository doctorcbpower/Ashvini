"""
Ashvini's side of the panel comparison (see stochocc_panel_side.py): the event integrator on the histories of dump_panel_histories.py, with the
settings of each configuration in panel_configs.py. Records M_star and M_Z,star of the smooth control and of N stochastic realisations.
    python ashvini_panel_side.py HISTORIES.npz OUT.json [--n 8] [--seed0 0] [--configs a,b,..] [--only KEY,KEY]
Configurations that map to a switch Ashvini does not have are written as null (none at present).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, _argv = sys.argv[:1], sys.argv
import compare_cells as C                                           # noqa: E402  (stochocc source on the path, EPS_FF, F_B, tvir_ratio)
sys.argv = _argv
from ashvini import utils                                           # noqa: E402
from ashvini.main import run_events                                 # noqa: E402
from ashvini.processes.reionization import uv_suppression_equilibrium   # noqa: E402
from panel_configs import ALL                                       # noqa: E402

UNSUPPORTED = ()


def config(gate, kw, ratio):
    c = {"sn.imf": "chabrier", "sn.delay_distribution": "stellar_lifetimes", "sn.m_sn_max": 100.0, "sn.lifetime_Z": 0.002,
         "sf.efficiency": C.EPS_FF, "sn.wind_model": "energy", "sn.eps_fb": kw.get("eps_fb", 0.1),
         "metals.Z_IGM_Zsun": kw.get("Z_IGM", 0.0) / 0.015}
    if gate == "H2": c["events.cooling_mass"] = 7e5
    else: c["events.cooling_T_vir_K"] = 1e4 * ratio
    if kw.get("rei", True):
        c.update({"reion.UVB_enabled": True, "reion.z_reion": 8.0, "reion.gamma": 15.0, "reion.omega": 2.0,
                  "events.reionised_below_z": 8.0, "events.cooling_T_vir_reionised_K": 1e4 * ratio})
    if "rec_frac" in kw or "rec_frac_Z" in kw:
        c.update({"events.recycling_fraction": kw.get("rec_frac", 0.0), "events.recycling_delay_in_crossing_times": kw.get("rec_kappa", 1.0)})
        if kw.get("rec_frac_Z") is not None: c["events.recycling_fraction_Z"] = kw["rec_frac_Z"]
    if "f_direct" in kw: c["metals.direct_loss_fraction"] = kw["f_direct"]
    if kw.get("f", 1.0) != 1.0: c.update({"sn.event_size_factor": kw["f"], "sn.E_SN_erg": 1e51 * kw["f"]})
    if kw.get("closure") == "momentum": c.update({"sn.wind_model": "momentum", "sn.f_p": kw["f_p"]})
    if "M_eps_cut" in kw: c.update({"events.coupling_change_mass": kw["M_eps_cut"], "events.eps_fb_above_change_mass": kw.get("eps_fb_hi", 0.0)})
    return C.P.base_config(**c)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("histories"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--configs", default=None); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    utils.Omega_b = C.F_B * utils.Omega_m
    H = np.load(a.histories); keys = [str(k) for k in H["keys"]]
    if a.only: keys = [k for k in keys if k in a.only.split(",")]
    names = a.configs.split(",") if a.configs else list(ALL)
    out = {}
    for ci, key in enumerate(keys):
        rec = {}
        for ni, name in enumerate(names):
            gate, kw = ALL[name]
            if any(u in kw for u in UNSUPPORTED) or f"M_{key}_{gate}" not in H.files: rec[name] = None; continue
            z, M, meta = H[f"z_{key}_{gate}"], H[f"M_{key}_{gate}"][None, :], H[f"meta_{key}_{gate}"]
            ratio = C.tvir_ratio(z[0], M[0, 0])
            c = config(gate, kw, ratio)
            Mg0 = C.F_B * meta[1]
            if kw.get("rei", True): Mg0 *= float(uv_suppression_equilibrium(meta[0], meta[1], 8.0, 15.0, 2.0))
            f = lambda o: [float(o["stars_mass"][0, -1]), float(o["stars_metals"][0, -1])]
            ctrl = f(run_events(M, np.zeros_like(M), z, config=c, gas_mass0=Mg0, sampler="smooth", sampler_kwargs={"K": 200}))
            s0 = a.seed0 + 1000 * (ci * len(names) + ni)
            stoch = [f(run_events(M, np.zeros_like(M), z, config=c, gas_mass0=Mg0, sampler="stochastic", seed=s0 + b)) for b in range(a.n)]
            rec[name] = dict(ctrl=ctrl, stoch=stoch, Mg0=Mg0)
        out[key] = rec; json.dump(out, open(a.out, "w")); print(key, "done", flush=True)


main()
