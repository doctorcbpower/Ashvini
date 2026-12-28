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
from .trials import trees

REDSHIFTS = (0.1, 1, 2, 4)
BINS = (10.75, 11.25, 11.75, 12.25, 12.75)          # log10 M_h
# name: (buoyancy wind, black hole: None / "bondi" / "starve", imposed cut-off)
CASES = {
    "none": (False, None, False),
    "cutoff": (False, None, True),
    "wind": (True, None, False),
    "bondi": (False, "bondi", False),
    "starve": (False, "starve", False),
    "wind+bondi": (True, "bondi", False),
    "wind+starve": (True, "starve", False),
}


def run_case(name):
    warnings.filterwarnings("ignore")
    wind, black_hole, cutoff = CASES[name]
    over = dict(R.FIDUCIAL)
    if not cutoff:
        over["accretion.hot_mass_Msun"] = None

    def edit(chain):
        if wind:
            chain.replace("feedback", BuoyancyWind(chain["feedback"]))
        if black_hole is not None:
            chain.replace("black_hole", BuoyantBlackHole(PLANCK18, starve=black_hole == "starve"))

    cols = {"mh": [], "ms": [], "mbh": []}
    for z, mass, rate, size in trees():
        it = GridIntegrator(config.override(**over))
        it.star_formation.size_factor = size
        it.edit_chain = edit
        state, _ = it.run(mass, rate, z)
        idx = [int(np.argmin(abs(z - zz))) for zz in REDSHIFTS]
        for key, value in (("mh", mass[:, idx]), ("ms", state.stars_mass[:, idx]), ("mbh", state.bh_mass[:, idx])):
            cols[key].append(value)
    return name, {k: np.vstack(v) for k, v in cols.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trees()                                                    # build the massive set once, before the workers
    with ProcessPoolExecutor() as pool:
        results = dict(pool.map(run_case, CASES))
    np.savez(OUT / "turnover.npz", **{f"{n}|{k}": v for n, d in results.items() for k, v in d.items()})

    print("median M* / Moster et al. (2018) in bins of log M_h")
    for j, z in enumerate(REDSHIFTS):
        print(f"\nz = {z}\n{'':14s}" + "".join(f"{x:>8}" for x in BINS))
        for name, d in results.items():
            row = [median_in_bin(d["mh"][:, j], d["ms"][:, j], x) / moster(10 ** x, z) for x in BINS]
            print(f"{name:14s}" + "".join(f"{v:8.2f}" for v in row))
    print("\nmedian log M_BH at z = 0.1")
    for name, d in results.items():
        if CASES[name][1]:
            row = [np.log10(max(median_in_bin(d["mh"][:, 0], d["mbh"][:, 0], x), 1.0)) for x in BINS]
            print(f"{name:14s}" + "".join(f"{v:8.2f}" for v in row))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = np.arange(10.5, 13.01, 0.25)
    for ax, j in zip(axes, (0, 2)):
        ax.plot(x, [np.log10(moster(10 ** v, REDSHIFTS[j])) for v in x], "k", lw=2.5, label="Moster et al. 2018")
        for name, d in results.items():
            y = [median_in_bin(d["mh"][:, j], d["ms"][:, j], v) for v in x]
            ax.plot(x, np.log10(np.maximum(y, 1.0)), "--" if name == "cutoff" else "-", label=name)
        ax.set(title=f"z = {REDSHIFTS[j]}", xlabel=r"log(M$_h$ / M$_\odot$)", ylim=(7, 12.3))
    axes[0].set_ylabel(r"log(M$_*$ / M$_\odot$)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "turnover.png", dpi=150)
    print(f"\nsaved turnover.npz and turnover.png in {OUT}")


if __name__ == "__main__":
    main()
