"""
How the figures of Menon & Power 2024 were made, as parts put into ``ashvini``'s GridIntegrator. A record, not a model to build on.

The behaviour was read from the authors' script of the time, "Merger_Tree_Routine.py" (not in this repository). The physics is the
package's; what is replaced here is only what that script did differently:

- cosmic time from the matter-dominated relation, starting at 0.13 Gyr at z = 25, with H0 = 0.0692 /Gyr, in the free-fall time, the
  UV term and the delay;
- every step has the mean length of the run, although the trees' steps (uniform in z) are far from equal in time;
- delayed feedback takes the star formation rate a fixed number of steps ago (papers/published.py, StepCountDelay);
- instantaneous feedback takes the redshift in the free-fall time and the mass loading from the step whose number is the halo's
  number in its bin (0 to 99), so both stay at z of about 25 for the whole run. Inflow and UV suppression use the right step.

The script stepped with fourth-order Runge-Kutta; the integrator's exact step for frozen rates gives the same to plotting accuracy.
The caller passes the trees' ``halo_growth_rates`` (|dm_h/dz|, read as Msun/Gyr).
The three keywords of simulate() replace these one at a time with what was intended (papers/separate_corrections.py).
"""
import numpy as np

from ashvini.components.delay import SupernovaDelay
from ashvini.components.star_formation import FreeFallStarFormation
from ashvini.constants import FREEFALL_IN_HUBBLE_TIMES
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import reionization

from ..published import StepCountDelay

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


class ScriptStarFormation(FreeFallStarFormation):
    """The free-fall law with the script's H(z)."""

    def rate_coefficient(self, redshift):
        return self.efficiency * _hubble(redshift) / FREEFALL_IN_HUBBLE_TIMES


class ScriptInflow:
    """The package's UV suppression and the script's H(z) and baryon fraction."""

    def __init__(self, cfg):
        self.reion = cfg.reion

    def rate(self, redshift, halo_mass, halo_mass_rate):
        accretion = OMEGA_B / OMEGA_M * halo_mass_rate
        r = self.reion
        if not r.UVB_enabled:
            return accretion
        return accretion * reionization.uv_suppression_rate_dependent(redshift, halo_mass, halo_mass_rate, _hubble,
                                                                     r.z_reion, r.gamma, r.omega)


class ScriptStep(Process):
    """Which step's time, redshift, halo mass and inflow the rates of a step are taken from."""
    name = "script_step"

    def __init__(self, halo_mass, inflow, redshift, length, z):
        self.halo_mass, self.inflow, self.redshift, self.length, self.z = halo_mass, inflow, redshift, length, z

    def __call__(self, f):
        f.dt = self.length[f.j]
        f.z = self.z(f.j)
        f.halo_mass = self.halo_mass[:, f.j]                 # the step's own values, not those at its start
        f.supply_rate = self.inflow[:, f.j]


def simulate(mass, mass_rate, redshift, cfg, true_step=False, step_redshift=False, delay_in_time=False):
    """
    Gas and stellar mass (n_halos, n_steps). ``mass`` and ``mass_rate`` are one whole bin, in the tree file's order.

    true_step: each step has its own length. step_redshift: instantaneous feedback uses the current step. delay_in_time: a lag of t_d.
    """
    t = cosmic_time(redshift)
    length = np.diff(t, prepend=t[0]) if true_step else np.full(len(t), (t[-1] - t[0]) / len(t))
    halo_number = np.arange(mass.shape[0])
    frozen = cfg.sn.type == "instantaneous" and not step_redshift

    def z(j):
        return redshift_at((t[halo_number] if frozen else t[j]) + length[j] / 2)

    model = GridIntegrator(cfg)
    model.star_formation = ScriptStarFormation(cfg)
    model.inflow = ScriptInflow(cfg)
    delay = SupernovaDelay if delay_in_time else StepCountDelay
    model.delay_factory = lambda _: delay(cfg, t)            # the script's clock, not the integrator's
    inflow = model.inflow.rate(np.broadcast_to(redshift, mass.shape), mass, mass_rate)
    model.edit_chain = lambda chain: chain.insert_after("supply", ScriptStep(mass, inflow, redshift, length, z)).remove("metals").remove("dust")
    state, _ = model.run(mass, mass_rate, redshift)
    return state.gas_mass, state.stars_mass
