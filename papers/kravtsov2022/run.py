"""
Kravtsov & Manwadkar (2022, MNRAS 514, 2667; "grumpy") with Ashvini. See REPRODUCE.md.

    python -m papers.kravtsov2022.run --foraois-config ~/MyCodes/foraois/config/planck2018_camb.yml
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ashvini import config, utils
from ashvini.analysis.half_mass_radius import stellar_half_mass_radius
from ashvini.components.inflow import CosmicInflow
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.halo_growth import grumpy_halo_growth_rate
from ashvini.trees.foraois_adapter import build_forest_masses

OUT = Path.home() / "Currentwork/Ashvini/kravtsov2022"
CHI_D, SCATTER_DEX, SPIN = 0.06, 0.25, 0.035          # R_d = CHI_D * R_200c, with a log-normal scatter per halo

# Table 1 of the paper
FIDUCIAL = {
    "sn.type": "instantaneous", "sn.wind_model": "stellar_mass", "sn.eta_norm": 3.6, "sn.eta_p": 0.35, "sn.eta_c": 4.5, "sn.eta_max": 2000.0,
    "sf.return_fraction": 0.44,
    "disc.enabled": True, "disc.star_formation_law": "molecular", "disc.spin_parameter": SPIN,
    "disc.angular_momentum_ratio": CHI_D * np.sqrt(2.0) / SPIN, "disc.h2_depletion_time_Gyr": 2.5, "disc.self_shielding_Msun_pc2": 0.2,
    "disc.dust_to_metals": 0.5,
    "accretion.smoothing_t_dyn": 0.0, "accretion.hot_mass_Msun": 4.0e11, "accretion.hot_sharpness": 4.0, "accretion.preventive_factor": 1.0,
    "reion.UVB_enabled": True, "reion.z_reion": 6, "reion.gamma": 15, "reion.omega": 2,
    "metals.Z_IGM_Zsun": 1.0e-3,
    # Table 1 gives y_Z = 0.06 per unit star formation rate, but the authors' code multiplies it by 1 - R, and only that matches Figure 8
    "metals.Z_yield": 0.06 * (1.0 - 0.44), "metals.wind_enhancement": 1.0,
    **{f"bh.seeding.{c}.enabled": False for c in ("pop3", "direct_collapse", "halo_mass_threshold")},
}

# the six wind models of Figures 3 and 7, in the panel order of the paper
WINDS = {
    "fiducial": {},
    "etap0.4": {"sn.eta_p": 0.4},
    "etap0": {"sn.eta_p": 0.0},
    "norm1.8": {"sn.eta_norm": 1.8, "sn.eta_p": 0.4},
    "norm7.2": {"sn.eta_norm": 7.2, "sn.eta_p": 0.4},
    "preventive": {"sn.eta_norm": 2.7, "accretion.preventive_factor": 0.6, "metals.wind_enhancement": 1.35},
}
OTHERS = {
    "zrei7": {"reion.z_reion": 7}, "zrei9": {"reion.z_reion": 9}, "noUV": {"reion.UVB_enabled": False},
    "ZIGM-5": {"metals.Z_IGM_Zsun": 1.0e-5}, "ZIGM-5_noUV": {"metals.Z_IGM_Zsun": 1.0e-5, "reion.UVB_enabled": False},
}
Z_SAVE = [8, 5, 3, 1, 0]


def trees(path, foraois_config, n, seed=1):
    """n main-progenitor histories with final masses log-uniform in 10^7.5 - 10^11.7 Msun, cached in path."""
    if not path.is_file():
        m0 = np.logspace(7.5, 11.7, n)
        mass, _, z, _ = build_forest_masses(str(foraois_config), m0, 0.0, 20.0, 0.00025, m_res_fraction=1e-4, seed=seed,
                                            algorithm="zh", backend="numba", pk_kmax_override=1e3)
        t = utils.time_at_z(z)
        nodes = np.unique(np.searchsorted(t, np.geomspace(t[0], t[-1], 150)).clip(0, len(t) - 1))     # a simulation's snapshot cadence
        np.savez(path, mass=mass[:, nodes], z=z[nodes], m0=m0)
    return np.load(path)


def model_grid(tree, n_steps):
    """(z, halo mass, growth rate) on a grid uniform in log time, the growth smoothed as in the paper (Section 2.1)."""
    t_nodes = utils.time_at_z(tree["z"])
    t = np.geomspace(t_nodes[0], t_nodes[-1], n_steps)
    z = utils.z_at_time(t)
    z[0], z[-1] = tree["z"][0], tree["z"][-1]
    rate = grumpy_halo_growth_rate(tree["mass"], tree["z"], z)
    mass = np.zeros((len(tree["mass"]), n_steps))
    for i, m in enumerate(tree["mass"]):
        alive = m > 0
        if alive.sum() >= 4:
            inside = t >= t_nodes[alive][0]
            mass[i, inside] = np.exp(CubicSpline(np.log(t_nodes[alive]), np.log(m[alive]))(np.log(t[inside])))
    return z, mass, np.where(mass > 0, rate, 0.0)


def run(name, z, mass, rate, size_factor):
    cfg = config.override(**{**FIDUCIAL, **WINDS.get(name, {}), **OTHERS.get(name, {})})
    integrator = GridIntegrator(cfg)
    integrator.inflow = CosmicInflow(cfg)
    integrator.star_formation.size_factor = size_factor
    state, _ = integrator.run(mass, rate, z)
    return state, integrator.star_formation


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--foraois-config", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--n-haloes", type=int, default=800)
    p.add_argument("--n-steps", type=int, default=1500)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    z, mass, rate = model_grid(trees(args.out / f"trees_{args.n_haloes}.npz", args.foraois_config.expanduser(), args.n_haloes), args.n_steps)
    size = 10.0 ** np.random.default_rng(2).normal(0.0, SCATTER_DEX, len(mass))
    keep = [int(np.argmin(abs(z - zz))) for zz in Z_SAVE]
    for name in [*WINDS, *OTHERS]:
        state, law = run(name, z, mass, rate, size)
        gas, stars, sfr = state.gas_mass, state.stars_mass, state.sfr
        out = {"m0": mass[:, -1], "z_save": z[keep], "gas": gas[:, -1], "stars": stars[:, -1], "sfr": sfr[:, -1],
               "gas_metals": state.gas_metals[:, -1], "stars_metals": state.stars_metals[:, -1],
               "stars_at": stars[:, keep], "mass_at": mass[:, keep]}
        if name in ("fiducial", "zrei9", "noUV"):
            out.update(z=z, stars_history=stars)
        if name == "fiducial":
            out.update(gas_history=gas, gas_metals_history=state.gas_metals, stars_metals_history=state.stars_metals, mass_history=mass)
            out["r_half"] = stellar_half_mass_radius(law, mass, gas, state.gas_metals, sfr, z)
        np.savez(args.out / f"{name}.npz", **out)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
