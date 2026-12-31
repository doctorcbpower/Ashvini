"""
The processes of the interval chain, in chain order: one section per slot, with the grid integrator's and the event integrator's
versions of a slot next to each other, and the processes they share once.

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

Reading one integrator against the other: ``GridIntegrator.build_chain`` (grid.py) and ``EventIntegrator.build_chains`` (events.py) list the
slots in this order, so each slot's section below is what to look at. Slots that are in one chain only say so. The event integrator's
discrete feedback, the explosion chain, is in explosions.py.
"""
import numpy as np

from .chain import Process
from ..components.gas import gas_and_stars_step, gas_runs_out
from ..components.gates import can_cool
from ..components.ode import exact_substep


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


# -------------------------------------------------------------------------------------------------------------------
# supply        (grid and event integrators each have their own)
# -------------------------------------------------------------------------------------------------------------------


class GridSupply(Process):
    """Gas accretion rate on to the galaxy, from the halo accretion rate and the UV suppression (computed for the whole run)."""
    name = "supply"

    def __init__(self, inflow_rate):
        self.inflow_rate = inflow_rate

    def __call__(self, f):
        f.supply_rate = self.inflow_rate[:, f.j - 1]


class EventSupply(Process):
    """Gas mass that reaches the reservoir: halo growth, UV suppression, then the inflow lag and the stored explosion energy."""
    name = "supply"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        supply = self.integ.supply(f.history, f.t_a, f.t_b, f.res)
        f.supply = self.integ.lag_and_bank(f.history, f.res, f.t_a, f.dt, supply)
        f.supply_rate = f.supply / f.dt


# -------------------------------------------------------------------------------------------------------------------
# star_formation        (shared)
# -------------------------------------------------------------------------------------------------------------------


class StarFormation(Process):
    """The star formation coefficient k (1/Gyr) of the star formation law, from the halo mass and the gas at the start of the interval."""
    name = "star_formation"

    def __init__(self, star_formation):
        self.star_formation = star_formation

    def __call__(self, f):
        # a single value shared by every halo, unless the law depends on the halo (disc: one value per halo)
        if getattr(self.star_formation, "needs_frame", False):
            f.k = self.star_formation.coefficient(f)
        else:
            f.k = self.star_formation.halo_rate_coefficient(f.z, f.halo_mass, f.gas)


# -------------------------------------------------------------------------------------------------------------------
# star_formation_threshold        (the grid's version works on all haloes at once)
# -------------------------------------------------------------------------------------------------------------------


class CoolingThreshold(Process):
    """Grid integrator: no stars form (k = 0) in haloes below the cooling threshold of ``events`` (components/gates.py)."""
    name = "star_formation_threshold"

    def __init__(self, events):
        self.events = events

    def __call__(self, f):
        f.k = np.where(can_cool(f.halo_mass, f.z, self.events), f.k, 0.0)


class StarFormationThreshold(Process):
    """No stars form in this substep (k = 0) while the halo is below the cooling threshold (events.cooling_T_vir_K or cooling_mass) or there is no gas; the supply just arrives."""
    name = "star_formation_threshold"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        if not self.integ.can_form_stars(f.history, f.t_a) or (f.gas + f.supply <= 0.0 and not self.integ.cfg.events.linear_signed):
            f.k = 0.0


# -------------------------------------------------------------------------------------------------------------------
# black_hole        (the same component in both, called with each integrator's own state)
# -------------------------------------------------------------------------------------------------------------------


class GridBlackHoleStep(Process):
    """Seed, grow and drive the AGN wind of the central black hole; the gas equation needs this step's accretion and wind."""
    name = "black_hole"

    def __init__(self, black_hole):
        self.black_hole = black_hole

    def __call__(self, f):
        has_gas = f.gas > 0
        gas_metallicity_prev = np.where(has_gas, f.gas_metals / np.where(has_gas, f.gas, 1.0), 0.0)
        f.bh_mass_new, f.bh_accretion, f.agn_wind = self.black_hole.step(
            f.j, f.dt, f.redshift_prev, f.z, f.halo_mass, f.gas, f.stars, gas_metallicity_prev, f.bh_mass,
            supply_rate=f.supply_rate,
        )


class EventBlackHoleStep(Process):
    """Seed, grow and drive the AGN wind of the central black hole over the substep (the grid integrator's component, see components/blackholes.py)."""
    name = "black_hole"

    def __init__(self, black_hole):
        self.black_hole = black_hole

    def __call__(self, f):
        z_mid = f.history.z_at_t(0.5 * (f.t_a + f.t_b))
        f.bh_mass_new, f.bh_accretion, f.agn_wind = self.black_hole.step(
            f.res, f.t_a, f.t_b, f.z, z_mid, f.halo_mass, f.gas, f.stars, f.gas_metals, f.supply_rate)


# -------------------------------------------------------------------------------------------------------------------
# feedback        (the continuous wind of the grid integrator; the event integrator's feedback is the explosion chain, explosions.py)
# -------------------------------------------------------------------------------------------------------------------


class GridFeedback(Process):
    """The continuous supernova wind: mass loading, and which earlier star formation drives it (none, present or delayed)."""
    name = "feedback"

    def __init__(self, wind_model, delay):
        self.wind_model, self.delay = wind_model, delay

    def __call__(self, f):
        f.feedback_type = self.delay.feedback_type(f.j)
        f.ML = self.wind_model.mass_loading(f.z, f.halo_mass, f.stellar_metallicity, f.stars)     # shape (N,)
        f.wind_sfr = self.delay.wind_sfr(f.j, f.feedback_type, f.k, f.gas, f.state)


class EventFeedback(Process):
    """No continuous wind between explosions: the feedback of the event integrator is the explosion chain, at each explosion's own time."""
    name = "feedback"

    def __call__(self, f):
        f.ML, f.wind_sfr, f.feedback_type = 0.0, 0.0, "delayed"


# -------------------------------------------------------------------------------------------------------------------
# gas_and_stars, metals, dust, floors        (shared)
# -------------------------------------------------------------------------------------------------------------------


class GasAndStars(Process):
    """Advance the gas in closed form (supply, star formation, wind, black hole, AGN wind) and form the stars."""
    name = "gas_and_stars"

    def __init__(self, signed=False, return_fraction=0.0, limit=True):
        self.signed = signed        # the linear diagnostic (events.linear_signed): negative gas forms negative stars
        self.return_fraction = return_fraction
        self.limit = limit          # winds take no more than the gas there is (off only for the clip_reservoir diagnostic; also off if signed)

    def __call__(self, f):
        f.gas_new, stars_formed, _, _ = gas_and_stars_step(
            f.gas, f.supply_rate, f.k, f.ML, f.wind_sfr, f.feedback_type, f.bh_accretion, f.agn_wind, f.dt, signed=self.signed,
            return_fraction=self.return_fraction,
        )
        if self.limit and not self.signed:
            ran_out, stars_out, fraction = gas_runs_out(f.gas, f.supply_rate, f.k, f.ML, f.wind_sfr, f.feedback_type, f.bh_accretion,
                                                        f.agn_wind, f.dt, self.return_fraction)
            if np.any(ran_out):
                f.gas_new = np.where(ran_out, 0.0, f.gas_new)
                stars_formed = np.where(ran_out, stars_out, stars_formed)
                # the metals and dust steps that follow take only what the winds could remove
                if f.feedback_type != "instantaneous":
                    f.ML = f.ML * fraction
                f.agn_wind = f.agn_wind * fraction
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
            f.gas_metals, f.stars_metals, f.supply_rate, f.k, f.ML, f.wind_sfr, f.gas, has_gas, gas_safe, f.dt,
            self.chemistry.agn_loss(f.agn_wind, has_gas, gas_safe),
        )


class Dust(Process):
    """Dust in the gas: yields, destruction by the explosions and the wind."""
    name = "dust"

    def __init__(self, chemistry):
        self.chemistry = chemistry

    def __call__(self, f):
        has_gas, gas_safe = _has_gas(f.gas)
        f.dust_new = self.chemistry.dust_step(f.dust, f.ML, f.wind_sfr, f.gas, has_gas, gas_safe, f.dt,
                                             self.chemistry.agn_loss(f.agn_wind, has_gas, gas_safe))


class Floors(Process):
    """
    Masses cannot be negative (the closed-form step can overshoot slightly); the stellar metallicity. With ``zero_without_gas`` an
    empty gas reservoir holds no metals or dust (the grid integrator's convention); without it they stay (the event integrator's:
    the yield of an explosion in an empty reservoir is kept for the gas that arrives later).
    """
    name = "floors"

    def __init__(self, zero_without_gas=True, floor_gas_and_stars=True):
        self.zero_without_gas = zero_without_gas
        self.floor_gas_and_stars = floor_gas_and_stars     # False: the clip_reservoir / linear_signed diagnostics let gas (and stars) go negative

    def __call__(self, f):
        if self.floor_gas_and_stars:
            f.gas_new = np.maximum(f.gas_new, 0.0)
            f.stars_new = np.maximum(f.stars_new, 0.0)
        f.gas_metals_new = np.maximum(f.gas_metals_new, 0.0)
        f.stars_metals_new = np.maximum(f.stars_metals_new, 0.0)
        f.dust_new = np.maximum(f.dust_new, 0.0)

        if self.zero_without_gas:
            no_gas = f.gas_new <= 0
            f.gas_metals_new = np.where(no_gas, 0.0, f.gas_metals_new)
            f.dust_new = np.where(no_gas, 0.0, f.dust_new)

        has_stars = f.stars_new > 0
        f.stellar_metallicity_new = np.where(has_stars, f.stars_metals_new / np.where(has_stars, f.stars_new, 1.0), 0.0)
        f.stars_metals_new = np.where(has_stars, f.stars_metals_new, 0.0)


# -------------------------------------------------------------------------------------------------------------------
# explosion_sampling        (event integrator only)
# -------------------------------------------------------------------------------------------------------------------


class ExplosionSampling(Process):
    """The stars formed in this substep will explode: sample when, and queue the explosions."""
    name = "explosion_sampling"

    def __init__(self, signed=False, return_fraction=0.0):
        self.signed = signed        # the linear diagnostic: negative star formation queues explosions of weight -1
        self.return_fraction = return_fraction      # stars_formed is net of it; supernovae come from all the stars formed

    def __call__(self, f):
        signed = self.signed
        if f.stars_formed > 0.0 or (signed and f.stars_formed != 0.0):
            _, _, offset = exact_substep(f.gas, f.supply, float(f.k) * (1.0 - self.return_fraction), f.dt)       # the consumption-weighted time of the star formation
            if signed:
                offset = 0.5 * f.dt         # the rate can change sign inside the substep: use the midpoint
            explosions = f.sampler.sample(f.t_a + offset, float(f.stars_formed) / (1.0 - self.return_fraction))          # negative star formation gives negative weights
            for t_sn, m, w in zip(explosions.t_gyr, explosions.mass_msun, explosions.weight):
                f.res.push(max(float(t_sn), f.t_b), float(m), float(w))
