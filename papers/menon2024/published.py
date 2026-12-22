"""
The numerics behind the figures of Menon & Power 2024, rewritten from a reading of the authors' script of the time (it is not in this
repository; "Merger_Tree_Routine.py"). A record of how the figures were made, not a model to build on.

What it does that ``ashvini`` does not:

- cosmic time from the matter-dominated relation, starting at 0.13 Gyr at z = 25, with H0 = 0.0692 /Gyr;
- every step has the mean length of the run, although the trees' steps (uniform in z) are far from equal in time;
- delayed feedback takes the star formation rate a fixed number of steps ago, the number that spans t_d at z = 25;
- instantaneous feedback takes the time in the free-fall time and the mass loading from the step whose number is the halo's number
  in its bin (0 to 99), so both stay at z of about 25 for the whole run. Inflow and UV suppression use the right step.

The caller passes the trees' ``halo_growth_rates`` (|dm_h/dz|, read as Msun/Gyr). H(z) in the UV term is in 1/Gyr, as it should be.
The three keywords of simulate() replace these one at a time with what was intended (papers/separate_corrections.py).
"""
import numpy as np

from ashvini.processes import reionization

H0, OMEGA_M, OMEGA_L, OMEGA_B = 0.0692, 0.308, 0.692, 0.0484      # H0 in 1/Gyr
T_START, Z_START = 0.13, 25.0
_K = 2.0 / (3.0 * H0 * np.sqrt(OMEGA_M))


def cosmic_time(z):
    """Gyr, matter dominated."""
    return T_START + _K * ((1.0 + z) ** -1.5 - (1.0 + Z_START) ** -1.5)


def redshift_at(t):
    return ((1.0 + Z_START) ** -1.5 + (t - T_START) / _K) ** (-2.0 / 3.0) - 1.0


def _hubble(z):
    return H0 * np.sqrt(OMEGA_M * (1.0 + z) ** 3 + OMEGA_L)


def simulate(mass, mass_rate, redshift, cfg, true_step=False, step_redshift=False, delay_in_time=False):
    """
    Gas and stellar mass (n_halos, n_steps). ``mass`` and ``mass_rate`` are one whole bin, in the tree file's order.

    ``cfg`` supplies sf.efficiency, sn.type, sn.epsilon_p, sn.delay_time and the reion parameters.
    true_step: each step has its own length. step_redshift: instantaneous feedback uses the current step. delay_in_time: a lag of t_d.
    """
    t = cosmic_time(redshift)
    n_halos, n_steps = mass.shape
    mean_step = (t[-1] - t[0]) / n_steps
    delayed, t_d, reion = cfg.sn.type == "delayed", cfg.sn.delay_time, cfg.reion
    gas, stars = np.zeros(n_halos), np.zeros(n_halos)
    gas_out, stars_out, sfr = (np.zeros((n_halos, n_steps)) for _ in range(3))
    halo_number = np.arange(n_halos)
    lag = 0                                             # steps up to t_d after the start

    for j in range(n_steps):
        h = (t[j] - t[j - 1] if j else 0.0) if true_step else mean_step
        accretion = OMEGA_B / OMEGA_M * mass_rate[:, j]
        if reion.UVB_enabled:
            accretion = accretion * reionization.uv_suppression_rate_dependent(
                np.full(n_halos, redshift[j]), mass[:, j], mass_rate[:, j], _hubble, reion.z_reion, reion.gamma, reion.omega)
        loading = cfg.sn.epsilon_p * (10 ** 11.5 / mass[:, j]) ** (1.0 / 3.0)
        after_delay = t[j] > t[0] + t_d
        lag += not after_delay
        source = (np.searchsorted(t, t[j] - t_d) if delay_in_time else j - lag) if delayed and after_delay else None
        start = t[j] if delayed or step_redshift else t[halo_number]

        def rates(offset, gas_now):
            z = redshift_at(start + offset)
            consumption = cfg.sf.efficiency * _hubble(z) / 0.141
            if not delayed:
                wind = loading * np.sqrt(9.0 / (1.0 + z)) * consumption * gas_now
            elif source is None:
                wind = 0.0
            else:
                wind = loading * np.sqrt(9.0 / (1.0 + z)) * sfr[:, source]
            formed = consumption * gas_now
            return accretion - formed - wind, formed

        k1 = rates(0.0, gas)
        k2 = rates(h / 2, gas + h * k1[0] / 2)
        k3 = rates(h / 2, gas + h * k2[0] / 2)
        k4 = rates(h, gas + h * k3[0])
        gas = np.maximum(gas + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6, 0.0)
        stars = np.maximum(stars + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6, 0.0)
        sfr[:, j] = cfg.sf.efficiency * _hubble(redshift[j]) / 0.141 * gas
        gas_out[:, j], stars_out[:, j] = gas, stars
    return gas_out, stars_out
