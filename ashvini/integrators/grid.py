import warnings

import numpy as np

from .. import utils
from ..chain import Chain, Frame, Process
from ..config import resolve
from ..state import State
from ..components.blackholes import make_black_hole
from ..components.chemistry import MetalsAndDust
from ..components.wind_model import make_wind_model
from ..components.delay import make_delay
from ..components.gas import gas_and_stars_step
from ..components.inflow import CosmicInflow
from ..components.disc import make_star_formation
from ..components.star_formation import FreeFallStarFormation


# ---------------------------------------------------------------------------------------------------------------------
# The processes of one step. Each reads and writes the Frame (see GridIntegrator.build_chain for what it holds) and nothing else;
# the arithmetic is that of the components they call. The step is: rates, black hole, supernova delay, gas and stars, metals, dust,
# non-negativity.
# ---------------------------------------------------------------------------------------------------------------------

class Rates(Process):
    """Rates frozen at the start of the step: gas accretion, star formation coefficient, wind mass loading."""
    name = "rates"

    def __init__(self, inflow_rate, star_formation, wind_model, delay):
        self.inflow_rate, self.star_formation, self.wind_model, self.delay = inflow_rate, star_formation, wind_model, delay

    def __call__(self, f):
        j, state = f.j, f.state
        f.dt = f.cosmic_time[j] - f.cosmic_time[j - 1]
        f.z_mid = utils.z_at_time(0.5 * (f.cosmic_time[j - 1] + f.cosmic_time[j]))
        f.gm_prev = state.gas_mass[:, j - 1]
        f.hm_prev = f.halo_mass[:, j - 1]
        f.has_gas = f.gm_prev > 0
        f.gm_prev_safe = np.where(f.has_gas, f.gm_prev, 1.0)
        f.feedback_type = self.delay.feedback_type(j)
        f.A_acc = self.inflow_rate[:, j - 1]
        # scalar, shared across haloes, unless the star formation law depends on the halo (disc: one value per halo)
        f.B_sf = self.star_formation.halo_rate_coefficient(f.z_mid, f.hm_prev, f.gm_prev)
        f.ML = self.wind_model.mass_loading(f.z_mid, f.hm_prev, state.stellar_metallicity[:, j - 1], state.stars_mass[:, j - 1])  # shape (N,)
        f.fastest = max(f.fastest, float(np.max(f.B_sf)) * f.dt)


class BlackHoleStep(Process):
    """Seed, grow and drive the AGN wind of the central black hole; the gas equation needs this step's accretion and wind."""
    name = "black_hole"

    def __init__(self, black_hole):
        self.black_hole = black_hole

    def __call__(self, f):
        j, state = f.j, f.state
        gas_metallicity_prev = np.where(f.has_gas, state.gas_metals[:, j - 1] / f.gm_prev_safe, 0.0)
        state.bh_mass[:, j], f.bh_accretion, f.agn_wind = self.black_hole.step(
            j, f.dt, f.redshift[j - 1], f.z_mid, f.hm_prev, f.gm_prev, state.stars_mass[:, j - 1],
            gas_metallicity_prev, state.bh_mass[:, j - 1],
        )


class SupernovaDelay(Process):
    """Which earlier star formation drives the supernova wind now (none, present or delayed)."""
    name = "supernova_delay"

    def __init__(self, delay):
        self.delay = delay

    def __call__(self, f):
        f.wind_sfr = self.delay.wind_sfr(f.j, f.feedback_type, f.B_sf, f.gm_prev, f.state)


class GasAndStars(Process):
    """Advance the gas reservoir in closed form and form the stars: accretion, star formation, wind, black hole, AGN wind."""
    name = "gas_and_stars"

    def __call__(self, f):
        j, state = f.j, f.state
        gas_raw, stars_formed, _, _ = gas_and_stars_step(
            f.gm_prev, f.A_acc, f.B_sf, f.ML, f.wind_sfr, f.feedback_type, f.bh_accretion, f.agn_wind, f.dt
        )
        state.gas_mass[:, j] = gas_raw
        state.stars_mass[:, j] = state.stars_mass[:, j - 1] + stars_formed


class Metals(Process):
    """Metals in the gas and locked in stars."""
    name = "metals"

    def __init__(self, chemistry):
        self.chemistry = chemistry

    def __call__(self, f):
        j, state = f.j, f.state
        state.gas_metals[:, j], state.stars_metals[:, j] = self.chemistry.metals_step(
            state.gas_metals[:, j - 1], state.stars_metals[:, j - 1], f.A_acc, f.B_sf, f.ML, f.wind_sfr,
            f.gm_prev, f.has_gas, f.gm_prev_safe, f.dt,
        )


class Dust(Process):
    """Dust in the gas: yields, destruction and the wind."""
    name = "dust"

    def __init__(self, chemistry):
        self.chemistry = chemistry

    def __call__(self, f):
        j, state = f.j, f.state
        state.dust_mass[:, j] = self.chemistry.dust_step(
            state.dust_mass[:, j - 1], f.ML, f.wind_sfr, f.gm_prev, f.has_gas, f.gm_prev_safe, f.dt
        )


class Floors(Process):
    """Enforce non-negativity, then set the star formation rate and the stellar metallicity at the new node."""
    name = "floors"

    def __init__(self, star_formation):
        self.star_formation = star_formation

    def __call__(self, f):
        j, state, redshift = f.j, f.state, f.redshift
        gas_mass, gas_metals, stars_mass, stars_metals = state.gas_mass, state.gas_metals, state.stars_mass, state.stars_metals
        dust_mass = state.dust_mass
        # Negative gas mass is set to zero first: the star formation rate below must be computed from the value after negative
        # masses are set to zero, not the closed-form update's raw output, which legitimately overshoots slightly negative when
        # the decay is fast relative to dt.
        gas_mass[:, j] = np.maximum(gas_mass[:, j], 0.0)
        state.sfr[:, j] = self.star_formation.halo_rate_coefficient(redshift[j], f.halo_mass[:, j], gas_mass[:, j]) * gas_mass[:, j]

        gas_metals[:, j] = np.maximum(gas_metals[:, j], 0.0)
        stars_mass[:, j] = np.maximum(stars_mass[:, j], 0.0)
        stars_metals[:, j] = np.maximum(stars_metals[:, j], 0.0)
        dust_mass[:, j] = np.maximum(dust_mass[:, j], 0.0)

        no_gas = gas_mass[:, j] <= 0
        gas_metals[:, j] = np.where(no_gas, 0.0, gas_metals[:, j])
        dust_mass[:, j] = np.where(no_gas, 0.0, dust_mass[:, j])

        has_stars_mass = stars_mass[:, j] > 0
        state.stellar_metallicity[:, j] = np.where(
            has_stars_mass,
            stars_metals[:, j] / np.where(has_stars_mass, stars_mass[:, j], 1.0),
            0.0,
        )
        stars_metals[:, j] = np.where(has_stars_mass, stars_metals[:, j], 0.0)


class GridIntegrator:
    """
    Integrates N haloes at once over the shared redshift grid of a merger tree, one step at a time. In each step the chain
    built by `build_chain` runs: rates, black hole (seed, grow, wind), supernova delay (which star formation drives the wind),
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
        """
        The chain of one step. The Frame it runs on holds, set by `run` before the first step: ``state`` (State), ``halo_mass``,
        ``redshift``, ``cosmic_time``, ``fastest``; and, for the step ending at node ``j``, what each process leaves for the
        next: ``dt, z_mid, gm_prev, hm_prev, has_gas, gm_prev_safe, feedback_type, A_acc, B_sf, ML`` (rates),
        ``bh_accretion, agn_wind`` (black hole), ``wind_sfr`` (supernova delay).
        """
        delay = delay if delay is not None else self.delay_factory(cosmic_time)
        black_hole = black_hole if black_hole is not None else self.black_hole_factory(cosmic_time, n_halos)
        chain = Chain([
            Rates(inflow_rate, self.star_formation, self.wind_model, delay),
            BlackHoleStep(black_hole),
            SupernovaDelay(delay),
            GasAndStars(),
            Metals(self.chemistry),
            Dust(self.chemistry),
            Floors(self.star_formation),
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

        frame = Frame(state=state, halo_mass=halo_mass, redshift=redshift, cosmic_time=cosmic_time, fastest=0.0)
        for j in range(1, n):
            frame.j = j
            chain(frame)

        if frame.fastest > 0.3:
            warnings.warn(f"star formation consumes up to {1 - np.exp(-frame.fastest):.0%} of the gas in one step: the result depends on the "
                          "redshift grid (feedback acts a supernova delay later than the step). Use a finer grid.", stacklevel=2)
        return state, cosmic_time
