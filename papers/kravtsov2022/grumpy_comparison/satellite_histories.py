"""
How much of the gap to the published dwarfs comes from the haloes. The paper uses subhaloes, which stop growing early; here the growth of
the isolated trees is stopped at z = 2 or z = 4. Also: haloes that start with their baryons.

    python -m papers.kravtsov2022.grumpy_comparison.satellite_histories
"""
import warnings

import numpy as np

from ashvini import utils
from ashvini.analysis.half_mass_radius import stellar_half_mass_radius
from papers.kravtsov2022 import run as R
from papers.kravtsov2022.figures import magnitude

from .common import N_STEPS, sizes_offsets, trees


def variant(z, mass0, rate0, z_stop=None, initial_gas=False):
    mass, rate = mass0.copy(), rate0.copy()
    if z_stop is not None:                              # growth ends at z_stop, as for a satellite after infall
        k = int(np.argmin(abs(z - z_stop)))
        mass[:, k:] = mass[:, k, None]
        rate[:, k:] = 0.0
    if initial_gas:
        t = utils.time_at_z(z)
        for i in range(len(mass)):
            alive = np.flatnonzero(mass[i] > 0)
            if len(alive) and alive[0] > 0:
                j = alive[0]
                rate[i, j] = mass[i, j] / (t[j] - t[j - 1])
    return mass, rate


def main():
    warnings.filterwarnings("ignore")
    z, mass0, rate0 = R.model_grid(trees(), N_STEPS)
    size = 10.0 ** sizes_offsets()
    for label, kw in (("isolated, as run.py", {}), ("growth stops at z = 2", dict(z_stop=2.0)), ("growth stops at z = 4", dict(z_stop=4.0)),
                      ("starts with its baryons", dict(initial_gas=True))):
        mass, rate = variant(z, mass0, rate0, **kw)
        state, law = R.run("fiducial", z, mass, rate, size)
        stars, peak = state.stars_mass[:, -1], mass[:, -1]
        r = stellar_half_mass_radius(law, mass, state.gas_mass, state.gas_metals, state.sfr, z)
        ms = " ".join("%.1e" % np.median(stars[abs(np.log10(peak / M)) < 0.15]) for M in (1e8, 1e9, 1e10))
        radii = " ".join("%.3f" % np.median(r[(r > 0) & (abs(np.log10(np.maximum(stars, 1e-30) / M)) < 0.25)]) for M in (1e4, 1e5, 1e6))
        mv = np.nan_to_num(magnitude(stars), nan=8.0)
        lit = next((10 ** x for x in np.arange(7.0, 10.0, 0.1) if (abs(np.log10(peak) - x) < 0.15).sum() >= 10
                    and (mv[abs(np.log10(peak) - x) < 0.15] < 0).mean() >= 0.5), np.nan)
        print(f"{label:24s} M* at Mh 1e8, 1e9, 1e10: {ms} | r_half at M* 1e4, 1e5, 1e6: {radii} kpc | half have M_V < 0 at {lit:.1e}", flush=True)


if __name__ == "__main__":
    main()
