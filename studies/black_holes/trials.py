"""
Black hole growth and winds, on the papers' trees to z = 5 and on new trees to z = 0.

    python -m studies.black_holes.trials z5              # gas, stars and black hole at z = 10, 7, 5
    python -m studies.black_holes.trials z0              # to z = 0, against Moster et al. (2018)

All runs use the standard Eddington limit (eddington_multiplier 9, i.e. (1 - eps) / eps at eps = 0.1), which is not the default.
z5 needs data/inputs/merger_trees.h5; z0 needs foraois for its trees (studies.feedback.common.forest). Results go to
OUT/black_holes_<set>.npz. Figures are not made.
"""
import argparse
import json
import warnings

import numpy as np

from ashvini import config, utils
from ashvini.components.black_hole_slimdisk import king_agn_wind_rate
from ashvini.components.blackholes import PZNK11BlackHole
from ashvini.paths import output_root
from papers import published
from papers.menon2024.run import SPEC

from ..feedback.common import forest, moster

OUT = output_root() / "black_holes"
SEEDS = {f"bh.seeding.{c}.enabled": True for c in ("pop3", "direct_collapse", "halo_mass_threshold")}
HEAVY = {"bh.seeding.halo_mass_threshold.enabled": True, "bh.seeding.halo_mass_threshold.M_halo_min": 1e8,
         "bh.seeding.halo_mass_threshold.M_seed": 1e5}
EDDINGTON = {"bh.eddington_multiplier": 9.0}
ON = {**SEEDS, **EDDINGTON}
SWITCHED = {**ON, "bh.wind_model": "msigma_energy"}

# name -> (overrides, coupling of a wind that is energy-driven from the seed, or None)
CASES = {
    "none": ({}, None),
    "default_wind": (ON, None),
    "heavy_seed": ({**HEAVY, **EDDINGTON}, None),
    "heavy_seed_more_supply": ({**HEAVY, **EDDINGTON, "bh.efficiency": 0.1, "bh.eta_agn": 5.0}, None),
    "energy_from_seed": (ON, 5e-4),
    "switched_5e-4": (SWITCHED, None),
    "switched_5e-3": ({**SWITCHED, "bh.epsilon_f": 5e-3}, None),
}
MODES = {"instantaneous": {"sn.type": "instantaneous"}, "delayed": {"sn.type": "delayed"}, "no_stars": {"sn.type": "no", "sf.efficiency": 0.0}}


class EnergyWindFromSeed(PZNK11BlackHole):
    """King (2003) energy-driven wind at every black hole mass, with no switch at M-sigma."""
    def __init__(self, cfg, cosmic_time, n_halos, epsilon_f):
        super().__init__(cfg, cfg, cosmic_time, n_halos)
        self.epsilon_f = epsilon_f

    def wind(self, growth_rate, bh_mass_mid, z_mid, hm_prev):
        return king_agn_wind_rate(growth_rate, halo_mass=hm_prev, redshift=z_mid, epsilon_f=self.epsilon_f)


def base_overrides():
    return dict(json.loads(SPEC.read_text())["inputs"]["base_overrides"])


def integrator_for(cfg, epsilon_f):
    it = published.integrator(cfg, "present")
    if epsilon_f:
        it.black_hole_factory = lambda t, n: EnergyWindFromSeed(cfg, t, n, epsilon_f)
    return it


def z5():
    inputs = json.loads(SPEC.read_text())["inputs"]
    masses = sorted(inputs["scenarios"]["inst_uv"]["masses_msun"])
    trees = published.Trees()
    z = trees.redshift
    keep = [int(np.argmin(abs(z - s))) for s in (10, 7, 5)]
    saved = {}
    for mass in masses:
        halo, rate = trees(mass, "present")
        if not halo.any():
            continue
        for mode, extra in MODES.items():
            for name, (over, epsilon_f) in CASES.items():
                cfg = config.override(**{**base_overrides(), **over, **extra})
                state, _ = integrator_for(cfg, epsilon_f).run(halo, rate, z)
                # medians of gas, stars and black hole mass at z = 10, 7, 5
                saved[f"{mode}|{name}|{mass:.0e}"] = np.median(np.stack([state.gas_mass[:, keep], state.stars_mass[:, keep],
                                                                        state.bh_mass[:, keep]]), axis=1)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "black_holes_z5.npz", **saved)
        for name in CASES:
            gas, stars, hole = saved[f"instantaneous|{name}|{mass:.0e}"][:, -1]
            print(f"{mass:.0e} z=5 {name:24s} gas {gas:.2e} stars {stars:.2e} bh {hole:.2e}", flush=True)


def z0():
    trees = forest("wide_40", (1e9, 1e10, 1e11, 1e12, 1e13, 1e14), 40, 0.00025, 1)
    halo, z, m0 = trees["hm"], trees["z"], trees["m0"]
    on = {"reion.UVB_enabled": True, "sn.type": "instantaneous"}
    saved = {}
    for name in ("none", "default_wind", "switched_5e-4", "switched_5e-3"):
        over, epsilon_f = CASES[name]
        stars = np.zeros(len(m0))
        for mass in np.unique(m0):
            s = m0 == mass
            cfg = config.override(**{**base_overrides(), **on, **over})
            state, _ = integrator_for(cfg, epsilon_f).run(halo[s], utils.growth_rates(halo[s], z), z)
            stars[s] = state.stars_mass[:, -1]
            del state
        saved[name] = stars
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "black_holes_z0.npz", m0=m0, Mh=halo[:, -1], **saved)
        print(f"{name:16s} M*/Moster: " + " ".join("%.0e %.2f" % (m, np.median(stars[m0 == m]) / moster(np.median(halo[m0 == m, -1]), 0.1))
                                                  for m in np.unique(m0)), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", choices=["z5", "z0"])
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    {"z5": z5, "z0": z0}[args.set]()


if __name__ == "__main__":
    main()
