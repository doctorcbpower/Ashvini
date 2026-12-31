"""
Whether a survey would find a Milky Way satellite, as applied by Manwadkar & Kravtsov (2022, MNRAS 516, 3944):

    sdss     M_V < (1.1 - log10 d/kpc) / 0.228 (Koposov et al. 2009; their eq. 3) and mu_V <= 30 mag/arcsec^2
    deep     their approximate cut for HSC-SSP and LSST year 1: M_V < 0, mu_V < 32, d < 300 kpc

Both count only galaxies with a half-light radius above 10 pc, to exclude objects that would pass for star clusters. These are
depths only: the fraction of the sky each survey covers is left to the caller.
"""
import numpy as np


def surface_brightness(M_V, r_half_pc):
    """Mean surface brightness within the projected half-light radius, mag/arcsec^2 (their eq. 4)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return M_V + 21.5721 + 2.5 * np.log10(2.0 * np.pi * np.square(r_half_pc))


def detected(M_V, distance_kpc, r_half_pc, survey="sdss"):
    """True where the survey finds the galaxy. distance_kpc is from the Sun. NaN M_V (no stars) is not found."""
    M_V, d, r = (np.asarray(x, dtype=float) for x in (M_V, distance_kpc, r_half_pc))
    mu = surface_brightness(M_V, r)
    if survey == "sdss":
        found = (M_V < (1.1 - np.log10(d)) / 0.228) & (mu <= 30.0)
    elif survey == "deep":
        found = (M_V < 0.0) & (mu < 32.0) & (d < 300.0)
    else:
        raise ValueError(f"unknown survey {survey!r}")
    return found & (r > 10.0)
