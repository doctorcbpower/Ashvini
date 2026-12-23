"""
Half-mass radius of the stars of a finished run with the molecular star formation law (Kravtsov & Manwadkar 2022, Section 2.6): stars form
where the H2 is, at a constant depletion time, and stay where they form, so the stellar profile is the time integral of the H2 profiles.
"""
import numpy as np

from .. import utils
from ..processes.molecular_hydrogen import h2_mass_within


def stellar_half_mass_radius(star_formation, halo_mass, gas_mass, gas_metals, sfr, redshift, n_radii=48, every=1):
    """
    Stellar half-mass radius (in the plane of the disc) in kpc at the last step, for each halo; 0 where no stars formed. star_formation is the
    MolecularStarFormation of the run; the other arrays are (haloes, steps) on the grid ``redshift``. ``every`` uses each k-th step.
    """
    radii = np.logspace(-2.5, 1.7, n_radii)                                     # kpc
    time = utils.time_at_z(redshift)
    steps = np.arange(1, len(redshift), every)
    formed = np.zeros((len(halo_mass), n_radii))
    for k, j in enumerate(steps):
        dt = time[steps[k + 1] if k + 1 < len(steps) else -1] - time[j] if every > 1 else time[j] - time[j - 1]
        r_d, dust_mw, u_mw = star_formation.disc_state(halo_mass[:, j], redshift[j], gas_mass[:, j], gas_metals[:, j], sfr[:, j - 1])
        h2 = h2_mass_within(radii[None, :], gas_mass[:, j, None], r_d[:, None], dust_mw[:, None], u_mw[:, None],
                            star_formation.cfg.disc.self_shielding_Msun_pc2)
        formed += h2 * dt
    out = np.zeros(len(halo_mass))
    for i, profile in enumerate(formed):
        if profile[-1] > 0:
            out[i] = np.exp(np.interp(0.5 * profile[-1], profile, np.log(radii)))
    return out
