"""
The grid integrator: follows N haloes at once, one step of the merger tree's redshift grid at a time. Rates are frozen at the start of
the step and each reservoir is advanced by the closed-form solution of its linear ODE. Its counterpart for individual supernovae, one
halo at a time, is integrators/events.py; the two share their processes (integrators/steps.py) and differ in the clock (this file's
`run`) and in the feedback (a continuous wind here, discrete explosions there).

The chain of one step (see ashvini.integrators.chain; each slot is described in integrators/steps.py):
  supply          gas accretion rate on to the galaxy, from the halo accretion rate and the UV suppression
  star_formation  the star formation coefficient
  black_hole      seed, grow, AGN wind
  feedback        the continuous supernova wind, driven by the star formation rate a delay ago
  gas_and_stars   advance the gas, form the stars
  metals, dust    chemistry
  floors          non-negative masses

Times are in Gyr, masses in Msun.
"""
import warnings

import numpy as np

from .. import utils
from .chain import Chain, Frame
from ..config import resolve
from ..run_params import EventParams
from ..state import State
from ..components.blackholes import make_black_hole
from ..components.chemistry import MetalsAndDust
from ..components.wind_model import make_wind_model
from ..components.delay import make_delay
from ..components.inflow import CosmicInflow
from ..components.disc import make_star_formation
from ..components.gates import can_cool, threshold_set
from .steps import CoolingThreshold, Dust, Floors, GasAndStars, GridBlackHoleStep, GridFeedback, GridSupply, Metals, StarFormation, start_interval


# options of section `events` that need individual explosions (the cooling thresholds of that section apply to both integrators)
EVENT_ONLY = ("inflow_delay_in_crossing_times", "recycling_fraction", "recycling_fraction_Z", "stored_energy_loss_time_myr",
              "reachable_gas_fraction", "coupling_change_mass", "wind_delay_in_crossing_times")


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
    ashvini.integrators.chain):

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
            GridSupply(inflow_rate),
            StarFormation(self.star_formation),
            *([CoolingThreshold(self.cfg.events)] if threshold_set(self.cfg.events) else []),
            GridBlackHoleStep(black_hole),
            GridFeedback(self.wind_model, delay),
            GasAndStars(return_fraction=self.cfg.sf.return_fraction),
            Metals(self.chemistry),
            Dust(self.chemistry),
            Floors(),
        ])
        if self.edit_chain is not None:
            self.edit_chain(chain)
        return chain

    def run(self, halo_mass, halo_mass_rate, redshift, gas_mass0=0.0, stars_mass0=0.0):
        """Returns the State (every array of shape (N, n)) and the cosmic time in Gyr."""
        ignored = [name for name in EVENT_ONLY if getattr(self.cfg.events, name) != getattr(EventParams(), name)]
        if ignored:
            warnings.warn(f"the grid integrator does not apply events.{', events.'.join(ignored)}: use the event integrator", stacklevel=2)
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

            chain(f)

            fastest = max(fastest, float(np.max(f.k)) * f.dt)
            state.gas_mass[:, j], state.stars_mass[:, j] = f.gas_new, f.stars_new
            state.gas_metals[:, j], state.stars_metals[:, j] = f.gas_metals_new, f.stars_metals_new
            state.dust_mass[:, j], state.bh_mass[:, j] = f.dust_new, f.bh_mass_new
            state.stellar_metallicity[:, j] = f.stellar_metallicity_new
            if getattr(self.star_formation, "needs_frame", False) or threshold_set(self.cfg.events):
                state.sfr[:, j] = f.k * f.gas_new          # the coefficient of this step (the law depends on the step's state)
            else:
                state.sfr[:, j] = self.star_formation.halo_rate_coefficient(redshift[j], halo_mass[:, j], f.gas_new) * f.gas_new

        if fastest > 0.3:
            warnings.warn(f"star formation consumes up to {1 - np.exp(-fastest):.0%} of the gas in one step: the result depends on the "
                          "redshift grid (feedback acts a supernova delay later than the step). Use a finer grid.", stacklevel=2)
        return state, cosmic_time
