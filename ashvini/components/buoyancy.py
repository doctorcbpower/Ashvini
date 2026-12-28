"""
Optional grid-integrator processes for the model of Bower et al. (2017) (physics: processes/buoyancy.py). Nothing uses them
unless asked:

    integrator.edit_chain = lambda chain: (chain.replace("feedback", BuoyancyWind(chain["feedback"]))
                                           .replace("black_hole", BuoyantBlackHole(cosmology, starve=True)))

BuoyancyWind replaces the supernova mass loading by eq. 6, which vanishes above the critical halo mass; the delay is the model's
own. BuoyantBlackHole replaces the model's black hole: Bondi growth at the density of eq. 9, up to the binding-energy limit. The
paper describes what happens next only in words (the black hole heats the corona and cuts off the supply); `starve=True` is our
simplest reading of it, no further inflow while the black hole is at the limit in a halo above the critical mass of eq. 5 (below
it there is no hot corona to heat, and the limit of a small halo is less than the seed mass). The black hole ejects gas only if `wind_cfg` is given:
then by the model's own AGN wind (components.blackholes.agn_wind_mass_rate) with the black_holes settings of that configuration.
"""
import numpy as np

from .. import utils
from ..integrators.chain import Process
from ..processes import buoyancy
from .blackholes import agn_wind_mass_rate


def _delta(z):
    E = utils.cosmo.H(z).to("1/s").value / utils.cosmo.H(0.0).to("1/s").value
    return E ** (2.0 / 3.0)


class BuoyancyWind(Process):
    """Supernova mass loading (M_h / M_crit)^(-8/9), none above M_crit."""
    name = "feedback"

    def __init__(self, feedback):
        self.feedback = feedback            # the model's own, for the delay and the star formation rate that drives the wind

    def __call__(self, f):
        self.feedback(f)
        f.ML = buoyancy.mass_loading(f.halo_mass, _delta(f.z))


class BuoyantBlackHole(Process):
    """Seed at M_h = 1e10, Bondi growth at the density of eq. 9 up to the binding-energy limit; optionally starve the galaxy."""
    name = "black_hole"

    def __init__(self, cosmology, starve=True, wind_cfg=None):
        self.cosmology, self.starve, self.wind_cfg = cosmology, starve, wind_cfg

    def __call__(self, f):
        bh = np.where((f.bh_mass <= 0) & (f.halo_mass >= buoyancy.M_HALO_SEED), buoyancy.M_SEED, f.bh_mass)
        grown = buoyancy.bondi_growth(bh, buoyancy.central_density(f.halo_mass, _delta(f.z)), f.dt)
        limit = buoyancy.binding_energy_limit(f.halo_mass, f.z, self.cosmology)
        new = np.maximum(bh, np.minimum(grown, limit))
        if self.starve:
            hot = f.halo_mass >= buoyancy.critical_mass(_delta(f.z))
            f.supply_rate = np.where(hot & (bh > 0) & (grown >= limit), 0.0, f.supply_rate)
        # accretion is taken from the gas, so it cannot exceed what is there (the seed itself is not)
        new = np.minimum(new, bh + np.maximum(f.gas + f.supply_rate * f.dt, 0.0))
        rate = (new - bh) / f.dt
        ejected = 0.0 if self.wind_cfg is None else agn_wind_mass_rate(rate, bh_mass=new, halo_mass=f.halo_mass, redshift=f.z,
                                                                        cfg=self.wind_cfg)
        f.bh_mass_new, f.bh_accretion, f.agn_wind = new, rate, ejected
