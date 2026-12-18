import warnings

import numpy as np

from .. import utils
from ..chain import Chain, Frame, Process
from .steps import Dust, Floors, GasAndStars, Metals, StarFormation, start_interval
from ..config import resolve
from ..state import State
from ..components.blackholes import make_black_hole
from ..components.chemistry import MetalsAndDust
from ..components.wind_model import make_wind_model
from ..components.delay import make_delay
from ..components.inflow import CosmicInflow
from ..components.disc import make_star_formation
from ..components.star_formation import FreeFallStarFormation


# ---------------------------------------------------------------------------------------------------------------------
# The processes that are the grid integrator's own. The others (star_formation, gas_and_stars, metals, dust, floors) are shared
# with the event integrator and live in integrators/steps.py, which also lists the Frame fields.
# ---------------------------------------------------------------------------------------------------------------------

class Supply(Process):
    """Gas accretion rate on to the galaxy, from the halo accretion rate and the UV suppression (computed for the whole run)."""
    name = "supply"

    def __init__(self, inflow_rate):
        self.inflow_rate = inflow_rate

    def __call__(self, f):
        f.supply_rate = self.inflow_rate[:, f.j - 1]


class BlackHoleStep(Process):
    """Seed, grow and drive the AGN wind of the central black hole; the gas equation needs this step's accretion and wind."""
    name = "black_hole"

    def __init__(self, black_hole):
        self.black_hole = black_hole

    def __call__(self, f):
        has_gas = f.gas > 0
        gas_metallicity_prev = np.where(has_gas, f.gas_metals / np.where(has_gas, f.gas, 1.0), 0.0)
        f.bh_mass_new, f.bh_accretion, f.agn_wind = self.black_hole.step(
            f.j, f.dt, f.redshift_prev, f.z, f.halo_mass, f.gas, f.stars, gas_metallicity_prev, f.bh_mass,
        )


class Feedback(Process):
    """The continuous supernova wind: mass loading, and which earlier star formation drives it (none, present or delayed)."""
    name = "feedback"

    def __init__(self, wind_model, delay):
        self.wind_model, self.delay = wind_model, delay

    def __call__(self, f):
        f.feedback_type = self.delay.feedback_type(f.j)
        f.ML = self.wind_model.mass_loading(f.z, f.halo_mass, f.stellar_metallicity, f.stars)     # shape (N,)
        f.wind_sfr = self.delay.wind_sfr(f.j, f.feedback_type, f.k, f.gas, f.state)


class GridIntegrator:
    """
    Integrates N haloes at once over the shared redshift grid of a merger tree, one step at a time. In each step the chain
    built by `build_chain` runs: supply, star formation, black hole (seed, grow, wind), feedback (the continuous wind),
    gas and stars, metals, dust, non-negativity. Within a step the rates are frozen at the start of the step and each reservoir
    is advanced by the closed-form solution of its linear ODE.

    Every component is an attribute and can be replaced before `run` with any object that has the same
    methods, e.g.

        integrator = GridIntegrator(cfg)
        integrator.star_formation = MyStarFormation(cfg)

    Components that need the time grid (the supernova delay and the black hole) are built in `run`, once
    the redshift grid is known; pass `black_hole_factory` or `delay_factory` to replace those.

    The order of the processes can be changed too, with `edit_chain`, a function that receives each chain `run` builds (see
    ashvini.chain):

        integrator.edit_chain = lambda chain: chain.insert_after("gas_and_stars", MyProcess())

    The processes and the Frame fields are those of integrators/steps.py, shared with the event integrator.
    """

    def __init__(self, config=None, growth_model=None, **slimdisk_overrides):
        self.config = config  # the explicit Config, or None for config.DEFAULT
        self.cfg = resolve(config)
        self.growth_model = growth_model if growth_model is not None else self.cfg.bh.growth_model
        self.slimdisk_overrides = slimdisk_overrides
        self.star_formation = make_star_formation(self.cfg)
        self.inflow = CosmicInflow(config)
        self.wind_model = make_wind_model(self.cfg)
        self.chemistry = MetalsAndDust(self.cfg)
        self.delay_factory = lambda cosmic_time: make_delay(self.cfg, cosmic_time)
        self.black_hole_factory = lambda cosmic_time, n_halos: make_black_hole(
            self.growth_model, self.cfg, self.config, cosmic_time, n_halos, **self.slimdisk_overrides
        )
        self.edit_chain = None

    def build_chain(self, cosmic_time, n_halos, inflow_rate, delay=None, black_hole=None):
        """The chain of one step (processes and Frame fields: integrators/steps.py). ``j``, ``state``, ``redshift_prev`` and ``bh_mass`` are the grid's own."""
        delay = delay if delay is not None else self.delay_factory(cosmic_time)
        black_hole = black_hole if black_hole is not None else self.black_hole_factory(cosmic_time, n_halos)
        chain = Chain([
            Supply(inflow_rate),
            StarFormation(self.star_formation),
            BlackHoleStep(black_hole),
            Feedback(self.wind_model, delay),
            GasAndStars(),
            Metals(self.chemistry),
            Dust(self.chemistry),
            Floors(),
        ])
        if self.edit_chain is not None:
            self.edit_chain(chain)
        return chain

    def run(self, halo_mass, halo_mass_rate, redshift, gas_mass0=0.0, stars_mass0=0.0):
        """Returns the State (every array of shape (N, n)) and the cosmic time in Gyr."""
        cosmic_time = utils.time_at_z(redshift)  # Gyr
        n = len(cosmic_time)
        N = halo_mass.shape[0]

        state = State.empty(N, n)
        state.gas_mass[:, 0] = gas_mass0
        state.stars_mass[:, 0] = stars_mass0

        redshift_bcast = np.broadcast_to(redshift, (N, n))
        gas_accretion_rate = self.inflow.rate(redshift_bcast, halo_mass, halo_mass_rate)
        chain = self.build_chain(cosmic_time, N, gas_accretion_rate)

        f = Frame(state=state)
        fastest = 0.0
        for j in range(1, n):
            # the state at the start of the step; rates are frozen at these values
            f.j, f.dt = j, cosmic_time[j] - cosmic_time[j - 1]
            f.z = utils.z_at_time(0.5 * (cosmic_time[j - 1] + cosmic_time[j]))
            f.redshift_prev = redshift[j - 1]
            f.halo_mass = halo_mass[:, j - 1]
            f.gas, f.stars = state.gas_mass[:, j - 1], state.stars_mass[:, j - 1]
            f.gas_metals, f.stars_metals = state.gas_metals[:, j - 1], state.stars_metals[:, j - 1]
            f.dust, f.bh_mass = state.dust_mass[:, j - 1], state.bh_mass[:, j - 1]
            f.stellar_metallicity = state.stellar_metallicity[:, j - 1]
            start_interval(f)
            f.bh_mass_new = f.bh_mass

            chain(f)

            fastest = max(fastest, float(np.max(f.k)) * f.dt)
            state.gas_mass[:, j], state.stars_mass[:, j] = f.gas_new, f.stars_new
            state.gas_metals[:, j], state.stars_metals[:, j] = f.gas_metals_new, f.stars_metals_new
            state.dust_mass[:, j], state.bh_mass[:, j] = f.dust_new, f.bh_mass_new
            state.stellar_metallicity[:, j] = f.stellar_metallicity_new
            state.sfr[:, j] = self.star_formation.halo_rate_coefficient(redshift[j], halo_mass[:, j], f.gas_new) * f.gas_new

        if fastest > 0.3:
            warnings.warn(f"star formation consumes up to {1 - np.exp(-fastest):.0%} of the gas in one step: the result depends on the "
                          "redshift grid (feedback acts a supernova delay later than the step). Use a finer grid.", stacklevel=2)
        return state, cosmic_time
