"""
Trial preventive feedback: a hot wind that holds back the infall, using the star formation rate of the previous step.
The inflow of the step is multiplied by 1 / (1 + R C): R is processes.feedback.infall_wind_ratio and C the share that is retained.

    integrator.edit_chain = lambda chain: chain.insert_after("feedback", PreventiveInflow(energy_fraction=0.3))
"""
import numpy as np

from .. import utils
from ..integrators.chain import Process
from ..processes import halo
from ..processes.cooling import shocked_cooling_over_dynamical_time, shock_temperature, virial_temperature_of
from ..processes.feedback import infall_wind_ratio


class PreventiveInflow(Process):
    """Inflow reduced by a hot wind: energy- or momentum-weighed against the infall."""
    name = "prevent"

    def __init__(self, energy_fraction, wind_speed_kms=None, retained=None):
        """
        energy_fraction  share of supernova energy in the hot wind: a number, or a function of v_c (cm/s)
        wind_speed_kms   None weighs energy against the infall's; a speed weighs momentum
        retained         None, or a function (v_c_cms, z, R) giving the share C of the effect that survives (see cooled_retention)
        """
        self.energy_fraction, self.retained = energy_fraction, retained
        self.wind_speed = None if wind_speed_kms is None else wind_speed_kms * 1.0e5

    def __call__(self, f):
        ok = (f.halo_mass > 0) & (f.supply_rate > 0)
        v_c = halo.v_esc_cms(np.where(f.halo_mass > 0, f.halo_mass, 1.0e9), f.z) / np.sqrt(2.0)
        eps = self.energy_fraction(v_c) if callable(self.energy_fraction) else self.energy_fraction
        ratio = infall_wind_ratio(f.state.sfr[:, f.j - 1], np.where(ok, f.supply_rate, 1.0), v_c,
                                  energy_fraction=eps, wind_speed_cms=self.wind_speed)
        kept = 1.0 if self.retained is None else self.retained(v_c, f.z, ratio)
        f.supply_rate = f.supply_rate * np.where(ok, 1.0 / (1.0 + ratio * kept), 1.0)


def cooled_retention(temperature, wind_speed_kms=300.0):
    """
    The share of the hot wind's effect that survives cooling over a halo dynamical time, 1 / (1 + t_dyn / t_cool). temperature is
    "wind" (a strong shock at wind speed + v_c) or "mix" (halo gas at T_vir sharing the wind's energy, (1 + R) T_vir).
    """
    def retained(v_c, z, ratio):
        T = shock_temperature(wind_speed_kms * 1.0e5 + v_c) if temperature == "wind" else (1 + ratio) * virial_temperature_of(v_c)
        cooling = shocked_cooling_over_dynamical_time(T, utils.cosmo.H(z).to("1/s").value, utils.Omega_b / utils.Omega_m)
        return 1.0 / (1.0 + 1.0 / cooling)
    return retained
