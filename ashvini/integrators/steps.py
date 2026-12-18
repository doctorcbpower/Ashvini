"""
The processes both time integrators run, one class each, on the same Frame fields.

The grid integrator (integrators/grid.py) and the event integrator (integrators/events.py) differ in how time advances and in how
feedback acts: a continuous wind driven by the lagged star formation rate, or discrete explosions at their own times. Everything
else is the same, so it is the same code. Both build an interval chain from these slots, in this order:

    supply          gas that reaches the reservoir                          integrator's own  (sets supply_rate)
    star_formation  the star formation coefficient k                        shared            (sets k)
    black_hole      seed, grow, AGN wind                                     the same component in both  (sets bh_mass_new, bh_accretion, agn_wind)
    feedback        the continuous wind                                      integrator's own  (sets ML, wind_sfr, feedback_type)
    gas_and_stars   advance the gas, form the stars                          shared
    metals          metals in gas and locked in stars                        shared
    dust            dust                                                     shared
    floors          non-negative masses, stellar metallicity                 shared

The Frame fields. The integrator fills the state at the start of the interval before the chain runs and stores the new values after:

    dt, z, halo_mass                         interval length (Gyr), redshift and halo mass used for the rates
    gas, stars, gas_metals, stars_metals, dust, bh_mass, stellar_metallicity      reservoirs at the start (arrays of shape (N,) in the
                                             grid integrator, floats in the event integrator)
    supply_rate                              Msun/Gyr reaching the reservoir                 (supply)
    k                                        star formation coefficient, 1/Gyr               (star_formation)
    bh_accretion, agn_wind                   Msun/Gyr removed by the black hole              (black_hole)
    ML, wind_sfr, feedback_type              mass loading, the star formation rate that drives the wind, and how it acts  (feedback)
    gas_new, stars_new, gas_metals_new, stars_metals_new, dust_new, bh_mass_new, stellar_metallicity_new    the reservoirs at the end

A new process goes between two of these and reads and writes the same names.
"""
import numpy as np

from ..chain import Process
from ..components.gas import gas_and_stars_step


def start_interval(f):
    """
    Set the defaults of an interval: every reservoir ends as it began and nothing acts on it, so that a chain with a process removed
    leaves that part of the model switched off instead of failing. Called by both integrators after they fill the start-of-interval
    state and before the chain runs.
    """
    f.gas_new, f.stars_new, f.gas_metals_new, f.stars_metals_new, f.dust_new = f.gas, f.stars, f.gas_metals, f.stars_metals, f.dust
    f.stellar_metallicity_new = f.stellar_metallicity
    f.bh_accretion = f.agn_wind = 0.0
    f.bh_mass_new = f.bh_mass
    f.ML, f.wind_sfr, f.feedback_type = 0.0, 0.0, "no"
    f.stars_formed = 0.0


def _has_gas(gas):
    """Where the reservoir holds gas, and the gas with empty reservoirs replaced by 1 so it can be divided by."""
    has = gas > 0
    return has, np.where(has, gas, 1.0)


class StarFormation(Process):
    """The star formation coefficient k (1/Gyr) of the star formation law, from the halo mass and the gas at the start of the interval."""
    name = "star_formation"

    def __init__(self, star_formation):
        self.star_formation = star_formation

    def __call__(self, f):
        # a single value shared by every halo, unless the law depends on the halo (disc: one value per halo)
        f.k = self.star_formation.halo_rate_coefficient(f.z, f.halo_mass, f.gas)


class GasAndStars(Process):
    """Advance the gas in closed form (supply, star formation, wind, black hole, AGN wind) and form the stars."""
    name = "gas_and_stars"

    def __call__(self, f):
        f.gas_new, stars_formed, _, _ = gas_and_stars_step(
            f.gas, f.supply_rate, f.k, f.ML, f.wind_sfr, f.feedback_type, f.bh_accretion, f.agn_wind, f.dt
        )
        f.stars_new = f.stars + stars_formed
        f.stars_formed = stars_formed


class Metals(Process):
    """Metals in the gas (IGM supply, yields, star formation, wind) and the metals locked in the stars that form."""
    name = "metals"

    def __init__(self, chemistry):
        self.chemistry = chemistry

    def __call__(self, f):
        has_gas, gas_safe = _has_gas(f.gas)
        f.gas_metals_new, f.stars_metals_new = self.chemistry.metals_step(
            f.gas_metals, f.stars_metals, f.supply_rate, f.k, f.ML, f.wind_sfr, f.gas, has_gas, gas_safe, f.dt
        )


class Dust(Process):
    """Dust in the gas: yields, destruction by the explosions and the wind."""
    name = "dust"

    def __init__(self, chemistry):
        self.chemistry = chemistry

    def __call__(self, f):
        has_gas, gas_safe = _has_gas(f.gas)
        f.dust_new = self.chemistry.dust_step(f.dust, f.ML, f.wind_sfr, f.gas, has_gas, gas_safe, f.dt)


class Floors(Process):
    """
    Masses cannot be negative (the closed-form step can overshoot slightly); the stellar metallicity. With ``zero_without_gas`` an
    empty gas reservoir holds no metals or dust (the grid integrator's convention); without it they stay (the event integrator's:
    the yield of an explosion in an empty reservoir is kept for the gas that arrives later).
    """
    name = "floors"

    def __init__(self, zero_without_gas=True):
        self.zero_without_gas = zero_without_gas

    def __call__(self, f):
        f.gas_new = np.maximum(f.gas_new, 0.0)
        f.gas_metals_new = np.maximum(f.gas_metals_new, 0.0)
        f.stars_new = np.maximum(f.stars_new, 0.0)
        f.stars_metals_new = np.maximum(f.stars_metals_new, 0.0)
        f.dust_new = np.maximum(f.dust_new, 0.0)

        if self.zero_without_gas:
            no_gas = f.gas_new <= 0
            f.gas_metals_new = np.where(no_gas, 0.0, f.gas_metals_new)
            f.dust_new = np.where(no_gas, 0.0, f.dust_new)

        has_stars = f.stars_new > 0
        f.stellar_metallicity_new = np.where(has_stars, f.stars_metals_new / np.where(has_stars, f.stars_new, 1.0), 0.0)
        f.stars_metals_new = np.where(has_stars, f.stars_metals_new, 0.0)
