"""
Does the Bower et al. (2017) mechanism (components/buoyancy.py) turn the stellar to halo mass relation over without an imposed
halo mass? Runs the trees and set-up of studies.feedback.trials with the imposed inflow cut-off removed, except in "cutoff".

    python -m studies.feedback.turnover

Run `python -m papers.kravtsov2022.run` first. Writes OUT/turnover.npz and turnover.png and prints a table.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config
from ashvini.components.buoyancy import BuoyancyWind, BuoyantBlackHole
from ashvini.cosmology import PLANCK18
from ashvini.integrators.grid import GridIntegrator
from papers.kravtsov2022 import run as R

from .common import OUT, median_in_bin, moster
from .envelope import behroozi13_mstar, behroozi19
from .trials import trees

TARGETS = (("Moster et al. (2018)", moster, "k", "-"), ("Behroozi et al. (2013)", behroozi13_mstar, "0.45", "-."),
           ("Behroozi et al. (2019)", behroozi19, "0.45", ":"))
REDSHIFTS = (0.1, 1, 2, 4)
BINS = (10.75, 11.25, 11.75, 12.25, 12.75)          # log10 M_h
# The AGN feedback modes of the model (config black_holes), as overrides
ETA = {}                                                                     # eta_agn Mdot_BH (0.5, the default)
MSIGMA = {"bh.sigma_feedback.enabled": True, "bh.sigma_feedback.growth_cap_enabled": True}   # eta_agn above M_sigma, growth capped
ENERGY = {"bh.wind_model": "msigma_energy"}                                  # King (2003) energy-driven above M_sigma
# growth_model "hobbs_slimdisk" is left out: on these trees its black holes take nearly all the gas, ending with most of the baryons
# of the most massive haloes and leaving the median galaxy without stars.
SEED = {"bh.seeding.halo_mass_threshold.enabled": True}                      # the set-up of the trials seeds no black holes

# name: (buoyancy supernova wind, black hole, imposed cut-off, overrides); black hole: "own" (the model's) / "buoyant" / "starve"
CASES = {
    "none": (False, "own", False, {}),
    "cutoff": (False, "own", True, {}),
    "own eta": (False, "own", False, {**SEED, **ETA}),
    "own msigma": (False, "own", False, {**SEED, **MSIGMA}),
    "own energy": (False, "own", False, {**SEED, **ENERGY}),
    "wind+starve": (True, "starve", False, {}),
    "buoy eta": (True, "buoyant", False, ETA),
    "buoy energy": (True, "buoyant", False, ENERGY),
    "buoy en+starve": (True, "starve", False, ENERGY),
}
# the buoyant black hole ejects gas only in these
EJECTS = ("buoy eta", "buoy energy", "buoy en+starve")


def run_case(name):
    warnings.filterwarnings("ignore")
    wind, black_hole, cutoff, extra = CASES[name]
    over = {**R.FIDUCIAL, **extra}
    if not cutoff:
        over["accretion.hot_mass_Msun"] = None
    cfg = config.override(**over)

    def edit(chain):
        if wind:
            chain.replace("feedback", BuoyancyWind(chain["feedback"]))
        if black_hole != "own":
            chain.replace("black_hole", BuoyantBlackHole(PLANCK18, starve=black_hole == "starve",
                                                         wind_cfg=cfg if name in EJECTS else None))

    cols = {"mh": [], "ms": [], "mbh": []}
    for z, mass, rate, size in trees():
        it = GridIntegrator(cfg)
        it.star_formation.size_factor = size
        it.edit_chain = edit
        state, _ = it.run(mass, rate, z)
        idx = [int(np.argmin(abs(z - zz))) for zz in REDSHIFTS]
        for key, value in (("mh", mass[:, idx]), ("ms", state.stars_mass[:, idx]), ("mbh", state.bh_mass[:, idx])):
            assert np.all(np.isfinite(value)), (name, key)
            cols[key].append(value)
    return name, {k: np.vstack(v) for k, v in cols.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trees()                                                    # build the massive set once, before the workers
    with ProcessPoolExecutor() as pool:
        results = dict(pool.map(run_case, CASES))
    np.savez(OUT / "turnover.npz", **{f"{n}|{k}": v for n, d in results.items() for k, v in d.items()})

    for label, target, _, _ in TARGETS:
        print(f"\nmedian M* / {label} in bins of log M_h")
        for j, z in enumerate(REDSHIFTS):
            print(f"\nz = {z}\n{'':14s}" + "".join(f"{x:>8}" for x in BINS))
            for name, d in results.items():
                row = [median_in_bin(d["mh"][:, j], d["ms"][:, j], x) / target(10 ** x, z) for x in BINS]
                print(f"{name:14s}" + "".join(f"{v:8.2f}" for v in row))
    print("\nmedian log M_BH at z = 0.1")
    for name, d in results.items():
        if d["mbh"].any():
            row = [np.log10(max(median_in_bin(d["mh"][:, 0], d["mbh"][:, 0], x), 1.0)) for x in BINS]
            print(f"{name:14s}" + "".join(f"{v:8.2f}" for v in row))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = np.arange(10.5, 13.01, 0.25)
    for ax, j in zip(axes, (0, 2)):
        for label, target, colour, style in TARGETS:
            ax.plot(x, [np.log10(target(10 ** v, REDSHIFTS[j])) for v in x], color=colour, ls=style, lw=2.5, label=label)
        for name, d in results.items():
            y = [median_in_bin(d["mh"][:, j], d["ms"][:, j], v) for v in x]
            style = "--" if name == "cutoff" else ":" if name.startswith("own") else "-"
            ax.plot(x, np.log10(np.maximum(y, 1.0)), style, label=name)
        ax.set(title=f"z = {REDSHIFTS[j]}", xlabel=r"log(M$_h$ / M$_\odot$)", ylim=(7, 12.3))
    axes[0].set_ylabel(r"log(M$_*$ / M$_\odot$)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "turnover.png", dpi=150)
    print(f"\nsaved turnover.npz and turnover.png in {OUT}")


if __name__ == "__main__":
    main()
