"""
How the figures of Menon & Power 2024 and Menon, Balu & Power were made, where that differs from the model in ``ashvini``.
It is shared by papers/menon2024 and papers/menon2025 to redraw them. It is not physics to build on.

- Trees: the ones both papers used, data/inputs/merger_trees.h5 (100 haloes in each of 11 mass bins, 30000 steps uniform in z).
- Accretion: that file's ``halo_growth_rates`` is |dm_h/dz|, and it was read as Msun/Gyr.
- Delay: supernovae act a fixed number of steps after the stars form: the number that spans t_d at z = 25. The steps are uniform in z,
  so the delay is 15 Myr at z = 25, about 100 Myr at z = 10 and 385 Myr at z = 5.
- UV suppression (2024 only): H(z) in km/s/Mpc where 1/Gyr is needed (docs/UV_SUPPRESSION_AUDIT.md).

- Dust (2025 only): grain destruction is M_swept * gamma * SFR / (stars formed in one step) with gamma = 1.3e-4, which does not depend
  on the dust mass and does depend on the step length. The paper's Equation 14 and the present model have neither property.

The "present" model has the same trees with dm_h/dt, a delay of t_d in time and H(z) in 1/Gyr.
"""
import h5py
import numpy as np

from ashvini import utils
from ashvini.components.delay import SupernovaDelay, make_delay
from ashvini.components.inflow import CosmicInflow
from ashvini.components.ode import linear_ode_step
from ashvini.constants import Mpc_cm
from ashvini.integrators.grid import GridIntegrator
from pathlib import Path
from ashvini.processes import reionization

TREES = Path(__file__).resolve().parents[1] / "data" / "inputs" / "merger_trees.h5"
MODELS = ("as_published", "present")


class Trees:
    """Halo mass and accretion rate (100, 30000) of one mass bin, on the shared redshift grid."""

    def __init__(self, path=TREES):
        if not path.is_file():
            raise FileNotFoundError(f"{path}: the papers' merger trees are not in git; see REPRODUCE.md")
        self.path = path
        with h5py.File(path, "r") as f:
            self.redshift = f["redshifts"][:]
        self.time = utils.time_at_z(self.redshift)

    def __call__(self, mass_bin, model):
        exponent = int(np.floor(np.log10(mass_bin)))
        with h5py.File(self.path, "r") as f:
            group = f[f"{int(round(mass_bin / 10 ** exponent)):02d}e{exponent:02d}"]
            mass = group["halo_masses"][:]
            if model == "as_published":
                return mass, group["halo_growth_rates"][:]
        rate = np.maximum(np.diff(mass, axis=1), 0.0) / np.diff(self.time)
        return mass, np.concatenate([rate, rate[:, -1:]], axis=1)


class StepCountDelay(SupernovaDelay):
    """The published delay: a lag of a fixed number of steps, counted over the first t_d of the run."""

    def __init__(self, cfg, cosmic_time):
        super().__init__(cfg, cosmic_time)
        lag = int(np.searchsorted(cosmic_time, cosmic_time[0] + cfg.sn.delay_time, side="right"))
        self.delay_idx = np.maximum(np.arange(len(cosmic_time)) - lag, -1)


class KmPerSecondInflow:
    """Inflow with H(z) in the UV term in km/s/Mpc (978 times too large), as in the code of 2024."""

    def __init__(self, cfg):
        self.cfg = cfg

    def rate(self, redshift, halo_mass, halo_mass_rate):
        r = self.cfg.reion
        hubble = lambda z: utils.hubble_rate_per_s(z) * Mpc_cm / 1.0e5
        suppression = reionization.uv_suppression_rate_dependent(redshift, halo_mass, halo_mass_rate, hubble,
                                                                 r.z_reion, r.gamma, r.omega)
        return utils.Omega_b / utils.Omega_m * halo_mass_rate * suppression


def integrator(cfg, model, uv_in_km_per_s=False):
    """A GridIntegrator that behaves as ``model``; uv_in_km_per_s applies to "as_published" only."""
    if model not in MODELS:
        raise ValueError(f"model {model!r}: use one of {MODELS}")
    out = GridIntegrator(cfg)
    published = model == "as_published"
    out.inflow = KmPerSecondInflow(cfg) if published and uv_in_km_per_s and cfg.reion.UVB_enabled else CosmicInflow(cfg)
    out.delay_factory = (lambda t: StepCountDelay(cfg, t)) if published else (lambda t: make_delay(cfg, t))
    return out


def published_dust(state, cosmic_time, redshift, halo_mass, cfg, wind_model, gamma=1.3e-4):
    """
    Dust mass (n_halos, n_steps) as the August 2025 code computed it (commit e234255, ashvini/dust.py and main.py), from the gas, stars and
    star formation rate of a run. Delayed feedback takes the star formation rate one (step-count) delay ago and instantaneous feedback
    the present one. The committed code used the delayed rate for both, but the published Figure 8 (dust regrowing at 0.5 Gyr with
    instantaneous feedback, 0.65 Gyr with delayed) is matched only with the present rate, so that is inferred from the figure.
    """
    lag = int(np.searchsorted(cosmic_time, cosmic_time[0] + cfg.sn.delay_time, side="right"))
    dust = np.zeros_like(state.gas_mass)
    for j in range(lag, len(cosmic_time)):
        back = lag if cfg.sn.type == "delayed" else 1
        sfr, gas = state.sfr[:, j - back], state.gas_mass[:, j - 1]
        formed = state.stars_mass[:, j - back] - state.stars_mass[:, j - back - 1]
        destruction = np.where(formed > 0, cfg.dust.m_swept * gamma * sfr / np.where(formed > 0, formed, 1.0), 0.0)
        destruction *= 1.0 - np.exp(-((gas / cfg.dust.m_crit) ** cfg.dust.dust_alpha))
        loading = wind_model.mass_loading(redshift[j], halo_mass[:, j - 1], state.stellar_metallicity[:, j - 1])
        decay = np.where(gas > 0, loading * sfr / np.where(gas > 0, gas, 1.0), 0.0)
        new = linear_ode_step(dust[:, j - 1], cfg.dust.dust_yield * sfr - destruction, decay, cosmic_time[j] - cosmic_time[j - 1])
        dust[:, j] = np.where(state.gas_mass[:, j] > 0, np.maximum(new, 0.0), 0.0)
    return dust


def output_times(time, n=1200):
    """Indices of about n steps evenly spaced in cosmic time, at which histories are saved."""
    return np.unique(np.searchsorted(time, np.linspace(time[0], time[-1], n)))
