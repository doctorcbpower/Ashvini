"""
What a host does to a satellite's stars, applied after its history has been integrated:

    stellar_bound_fraction   tidal stripping of stars, from the fraction of the peak halo mass still bound
                             (Smith et al. 2016, ApJ 833, 109, eqs 2-5)
    disc_disrupted           destruction by the host's central disc, as a cut in pericentre (Garrison-Kimmel et al. 2017,
                             MNRAS 471, 1709: a disc removes most subhaloes passing within about 20 kpc)

The bound halo mass and the pericentres come from the simulation that supplied the orbits. A dark-matter-only run has the
halo's tidal stripping but no disc, which is why the second is added separately.
"""
import numpy as np

# f_str = 1 - exp(-a f_DM), a by the stellar effective radius over the halo's virial radius at its peak mass. Fitted to
# cluster galaxies with M* > 2e9 Msun/h, so applying it to dwarfs is an extrapolation.
STRIPPING_A = {"all": 14.20, "concentrated": 23.94,       # r_eff/r_vir < 0.025
               "intermediate": 11.87, "extended": 8.60}   # 0.025 - 0.04, and > 0.04
DISC_PERICENTRE_KPC = 20.0


def stellar_bound_fraction(halo_bound_fraction, size="concentrated"):
    """Fraction of the stellar mass still bound, given the halo mass now over its peak. size: a key of STRIPPING_A."""
    f = np.clip(np.asarray(halo_bound_fraction, dtype=float), 0.0, 1.0)
    return -np.expm1(-STRIPPING_A[size] * f)


def disc_disrupted(pericentre_kpc, r_cut_kpc=DISC_PERICENTRE_KPC):
    """True where the smallest pericentre (physical kpc) is inside r_cut_kpc. NaN, no pericentre yet, is not disrupted."""
    return np.asarray(pericentre_kpc, dtype=float) < r_cut_kpc
