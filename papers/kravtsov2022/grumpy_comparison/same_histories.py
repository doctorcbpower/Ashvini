"""
How much of the halo-by-halo difference comes from the halo histories: Ashvini is given GRUMPY's.

    python -m papers.kravtsov2022.grumpy_comparison.same_histories
"""
import warnings

import numpy as np

from ashvini import utils
from papers.kravtsov2022 import run as R

from .common import N_STEPS, grumpy, sizes_offsets, trees


def main():
    warnings.filterwarnings("ignore")
    z, mass, rate = R.model_grid(trees(), N_STEPS)
    t = utils.time_at_z(z)
    g = grumpy()
    theirs, theirs_rate = np.zeros_like(mass), np.zeros_like(mass)
    for i in range(len(mass)):
        inside = t >= g["t"][i, 0]
        theirs[i, inside] = np.exp(np.interp(t[inside], g["t"][i], np.log(g["y"][i, 0])))
        theirs_rate[i, inside] = np.gradient(theirs[i, inside], t[inside])
    size = 10.0 ** sizes_offsets()
    stars, m0 = g["y"][:, 2, -1], g["y"][:, 0, -1]
    print("Ashvini / GRUMPY in M*, median (16-84%), for M_h < 1e9, 1e9-1e10, 1e10-1e11, > 1e11 Msun")
    for label, m, r in (("own histories", mass, rate), ("GRUMPY's M_h(t)", theirs, theirs_rate)):
        state, _ = R.run("fiducial", z, m, r, size)
        ratio = state.stars_mass[:, -1] / stars
        cells = []
        for lo, hi in ((7.5, 9), (9, 10), (10, 11), (11, 11.9)):
            k = (np.log10(m0) >= lo) & (np.log10(m0) < hi) & (stars > 0)
            cells.append("%.2f (%.2f-%.2f)" % tuple(np.percentile(ratio[k], [50, 16, 84])))
        print("%-18s" % label, " | ".join(cells))


if __name__ == "__main__":
    main()
