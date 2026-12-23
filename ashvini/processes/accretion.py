"""
Baryon inflow onto the halo.

The halo brings in baryons at the cosmic fraction, reduced by two factors,

    Mdot_in = zeta_UV(z, M_halo) zeta_cold(M_halo, ...) f_b Mdot_halo.

zeta_UV is the Okamoto et al. (2008) step: haloes below a filtering mass cannot hold on to photoheated gas after reionisation.
zeta_cold is the fraction of the inflow that reaches the galaxy cold rather than being shocked in a hot halo. Two forms are
available: a step in halo mass at M_hot, or the Correa et al. (2018) fraction f_cold + f_hot r_cool / R_200.

Mdot_halo is either the tabulated growth rate ('rate') or the mass the halo actually gains on the integration grid
('conservative'), which makes the cumulative inflow equal f_b times the mass gained, times the suppression, by construction.
"""
import numpy as np

from ..constants import Gyr_s, Msun_g
from .hot_halo_correa18 import zeta_correa18
from ..fiducial_parameters import FIDUCIAL
from . import reionization
from .halo_structure import virial_radius_velocity


def halo_growth_this_step(halo_mass_now, halo_mass_next, dt, scheme, tabulated_rate=None):
    """
    Halo growth rate (g/s) for one step, with the mass gained and the mass lost on the grid.

    'conservative': the gain is max(M_next - M_now, 0) and the rate is that over dt; a loss of halo mass is counted, not
    delivered as negative inflow. 'rate': the tabulated rate is used and gain and loss are not tracked (returned as zero).
    """
    if scheme == "rate":
        zeros = np.zeros_like(halo_mass_now)
        return tabulated_rate, zeros, zeros
    dM = halo_mass_next - halo_mass_now
    return np.maximum(dM, 0.0) / dt, np.maximum(dM, 0.0), np.maximum(-dM, 0.0)


def cold_hot_mode_suppression(M_halo_msun, M_hot=FIDUCIAL.M_hot, phi=FIDUCIAL.phi_coldhot):
    """
    zeta_ch(M_halo) = 1 - s(M_halo/M_hot, phi) -- Eq. coldhot: the soft
    step-function suppression of baryonic inflow once the halo grows
    massive enough to sustain a virial shock and transition from cold- to
    hot-mode accretion (Birnboim & Dekel 2003; Keres et al. 2005, 2009;
    Dekel & Birnboim 2006; Dekel et al. 2009), reusing the same step
    function s(x,y) already implemented for UV suppression
    (processes.reionization.s) rather than a second, independent formula (cf.
    Kravtsov & Manwadkar 2022). M_hot=4e11 Msun lies within this paper's
    own 3e10-3e13 Msun halo-mass grid, so this term is expected to matter
    mainly for the more massive halos in the sample.
    """
    M_halo_msun = np.asarray(M_halo_msun, dtype=float)
    mu_hot = np.where(M_halo_msun > 0, M_halo_msun / M_hot, 1e-30)
    return 1.0 - reionization.s(mu_hot, phi)


def cold_mode_fraction(halo_mass, growth_rate, z, *, hot_halo, M_hot, phi_coldhot, correa18_options, cosmology):
    """Fraction of the inflow that arrives cold: the step in halo mass ('step') or the Correa et al. 2018 form ('correa18')."""
    if hot_halo == "step":
        return cold_hot_mode_suppression(halo_mass / Msun_g, M_hot=M_hot, phi=phi_coldhot)      # the step is in Msun
    R_cm, V_cms = virial_radius_velocity(np.where(halo_mass > 0, halo_mass, Msun_g), z, cosmology)
    # zeta_correa18 works in Msun and Msun/Gyr
    return zeta_correa18(halo_mass / Msun_g, growth_rate * Gyr_s / Msun_g, R_cm, V_cms, z=z, **(correa18_options or {}))


def baryon_inflow_rate(growth_rate, zeta_uv, f_b, zeta_cold):
    """Mdot_in = zeta_UV zeta_cold f_b Mdot_halo (g/s); zeta_UV is the UV suppression (processes.reionization.uv_suppression_equilibrium)."""
    return zeta_uv * zeta_cold * f_b * growth_rate


def smoothed_rate(rate, time, tau):
    """
    A rate passed through a store that empties on the timescale tau,

        dS/dt = rate - S / tau,     released = S / tau,

    solved exactly over each step. ``rate`` (..., n) is constant from time[j] to time[j + 1] (the last step repeats the one before);
    ``time`` and ``tau`` are (n,). Entry j of the result is the mean released over step j. Nothing is released before it has arrived,
    and what has not been released by the end stays in the store, which starts full, at rate[..., 0] * tau[0]. With tau fixed a
    steady rate passes through unchanged; while tau grows the store grows with it, and less comes out than goes in.
    """
    rate = np.asarray(rate, dtype=float)
    dt = np.diff(time)
    dt = np.append(dt, dt[-1])
    out = np.empty_like(rate)
    store = rate[..., 0] * tau[0]
    for j in range(rate.shape[-1]):
        kept = np.exp(-dt[j] / tau[j])
        new_store = store * kept + rate[..., j] * tau[j] * (1.0 - kept)
        out[..., j] = (store + rate[..., j] * dt[j] - new_store) / dt[j]
        store = new_store
    return out
