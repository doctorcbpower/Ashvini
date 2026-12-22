"""
Stochastic_Occupation's side of the panel comparison: the same trees, gates and settings as analysis/panel_run.py (smooth control and stochastic
realisations from the gate crossing to z_obs; records M_star and M_Z,star). Run from the Stochastic_Occupation root as in dump_panel_histories.py:
    python stochocc_panel_side.py HISTORIES.npz OUT.json [--n 8] [--seed0 0] [--configs a,b,..] [--only KEY,KEY]
Realisation b of a cell uses seed seed0 + 1000 * (cell index) + b, so every cell has its own noise (as in the Ashvini side).
"""
import argparse, json, os, sys
for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
sys.path[:0] = ["src", "analysis"]
from common import setup, build_tree, PCHTables, CONFIG_PATH, HaloTrajectory, PARAMS_BASE
from stochocc.engine import Params, evolve_branch
from stochocc.imf import WeightedQuadratureSampler
from stochocc.matching import mass_crossing, cooling_crossing
from stochocc import reionization as R
import prod as P
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel_configs import ALL

ap = argparse.ArgumentParser(); ap.add_argument("histories"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed0", type=int, default=0)
ap.add_argument("--configs", default=None); ap.add_argument("--only", default=None)
a = ap.parse_args()
H = np.load(a.histories); keys = [str(k) for k in H["keys"]]
if a.only: keys = [k for k in keys if k in a.only.split(",")]
names = a.configs.split(",") if a.configs else list(ALL)
cosmo, ctime, _ = setup(); tab = PCHTables.from_config(CONFIG_PATH, z_max=45.0, M_res=1e4)
nu0 = Params(**PARAMS_BASE, imf="chabrier", eps_fb=0.1).nu_SN


def params(gate, kw):
    f = kw.get("f", 1.0)
    pk = dict(eps_fb=kw.get("eps_fb", 0.1), nu_SN=nu0 / f, E_SN_erg=1e51 * f, chemistry=("closure" not in kw), Z_IGM=kw.get("Z_IGM", 0.0))
    if "rec_frac" in kw or "rec_frac_Z" in kw: pk.update(rec_frac=kw.get("rec_frac", 0.0), rec_frac_Z=kw.get("rec_frac_Z"), rec_kappa=kw.get("rec_kappa", 1.0))
    if "closure" in kw: pk.update(closure=kw["closure"], f_p=kw["f_p"])
    if "f_direct" in kw: pk.update(f_direct=kw["f_direct"])
    if "M_eps_cut" in kw: pk.update(M_eps_cut=kw["M_eps_cut"], eps_fb_hi=kw.get("eps_fb_hi", 0.0))
    if kw.get("rei", True): pk.update(z_rei=8.0, z_gate_switch=8.0)
    if gate == "H2": pk.update(M_gate_msun=7e5)
    return Params(**PARAMS_BASE, imf="chabrier", **pk, **P.PROD)


out = {}
for ci, key in enumerate(keys):
    z_obs, M0, seed = key.split("_"); z_obs, M0, seed = float(z_obs), float(M0), int(seed)
    if f"M0_{key}" in H.files: M0 = float(H[f"M0_{key}"])      # the exact mass the history was dumped from (the key holds 4 digits)
    tree = build_tree(tab, M0, seed=seed, M_res=1e4, z0=z_obs); traj = HaloTrajectory(tree, 0, cosmo, ctime); rec = {}
    for ni, name in enumerate(names):
        gate, kw = ALL[name]; p = params(gate, kw)
        cr = mass_crossing(traj, 7e5) if gate == "H2" else cooling_crossing(traj, T_thresh=1e4)
        if cr is None or f"M_{key}_{gate}" not in H.files: rec[name] = None; continue
        t0, t1 = cr["t_cross"], traj.t_max
        Mg0 = p.f_b * p.f_ret * cr["M_h_cross"]
        if p.z_rei is not None: Mg0 *= float(R.f_ret_reionization(cr["M_h_cross"], cr["z_cross"], p.z_rei, p.reion_gamma, p.reion_omega))
        dtm = 0.2 * (t1 - t0)
        smp = WeightedQuadratureSampler(p.nu_SN, 200, 1.0, p.imf_slope, p.lifetime_scale, p.lifetime_Z)
        cs = evolve_branch(traj, p, np.random.default_rng(0), t0, t1, dtm, M_g0=Mg0, record_history=False, sampler=smp)[0]
        r = dict(ctrl=[cs.M_star, cs.M_Zs], stoch=[], Mg0=Mg0)
        for b in range(a.n):
            st = evolve_branch(traj, p, np.random.default_rng(a.seed0 + 1000 * (ci * len(names) + ni) + b), t0, t1, dtm, M_g0=Mg0, record_history=False)[0]
            r["stoch"].append([st.M_star, st.M_Zs])
        rec[name] = r
    out[key] = rec; json.dump(out, open(a.out, "w")); print(key, "done", flush=True)
