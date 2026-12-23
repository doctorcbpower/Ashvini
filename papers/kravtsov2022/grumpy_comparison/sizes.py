"""
Stellar half-mass radii from GRUMPY's H2 profile (its MH2 and rhalf functions), on every third halo, against Ashvini's.

    GRUMPY_DIR=/path/to/GRUMPY python -m papers.kravtsov2022.grumpy_comparison.sizes
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .common import N_HALOES, ashvini, grumpy
from .run_grumpy import BASE, COSMO, setup


def one(i):
    """The radius holding half of the stars, which form where the H2 is, summed over every fifth of GRUMPY's output steps."""
    warnings.filterwarnings("ignore")
    s = setup()
    gm, f = s["gm"], grumpy()
    y, t, size = f["y"][i], f["t"][i], s["d"]["size"][i]
    z = s["zspl"](t)
    c, p = COSMO, BASE
    rh = float(gm.rhalf(y[0].max(), z[np.argmax(y[0])], c["h23i"], c["Om0"], c["OmL"]) * 10.0 ** size)
    grid = np.linspace(0.001 * rh, 3 * rh, 100)
    total = np.zeros(100)
    sfr = np.gradient(y[2], t) / p["Rloss1"]
    for j in range(0, 1000, 5):
        _, _, _, profile, _, x_hi = gm.MH2(Mh=y[0, j], Mg=max(y[1, j], 1e-6), MZg=y[3, j], sfr=max(sfr[j], 0.0), z=z[j], h23i=c["h23i"],
                                           Om0=c["Om0"], OmL=c["OmL"], Zsun=p["Zsun"], Z_IGM=p["Z_IGM"] / p["Zsun"],
                                           SigHIth=p["SigHIth"], irstar=1, rpert=size, h2_model="gd14")
        total += [2 * np.pi * profile.integral(0.001 * rh, min(x_hi, r)) for r in grid]
    if not total[-1] > 0:
        return 0.0
    below = np.flatnonzero(total < 0.5 * total[-1])
    return grid[below[-1]] if len(below) else 0.0


if __name__ == "__main__":
    index = np.arange(0, N_HALOES, 3)
    with ProcessPoolExecutor(max_workers=8) as pool:
        r = np.array(list(pool.map(one, index, chunksize=2)))
    a, stars = ashvini(), grumpy()["y"][index, 2, -1]
    for c in range(3, 11):
        kg = (r > 0) & (abs(np.log10(np.maximum(stars, 1e-30)) - c) < 0.3)
        ka = (a["r_half"] > 0) & (abs(np.log10(np.maximum(a["stars"], 1e-30)) - c) < 0.3)
        if kg.any() and ka.any():
            print("M* = 1e%-2d  half-mass radius (kpc): GRUMPY %.3f (n=%d) | Ashvini %.3f" % (c, np.median(r[kg]), kg.sum(), np.median(a["r_half"][ka])))
