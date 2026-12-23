"""
Trial supernova winds whose mass loading depends on the state of the disc. Each is a process that takes the place of "feedback" in the
grid integrator's chain (the delay model still decides which star formation drives the wind, and only the loading changes):

    integrator.edit_chain = lambda chain: chain.replace("feedback", SurfaceDensityWind(chain["feedback"], integrator.star_formation, ...))

The star formation law must be one with a disc (disc.enabled).
"""
import numpy as np

from .disc import scale_length_kpc
from .wind_model import EnergyDrivenWind, MomentumDrivenWind
from ..config import override
from ..constants import Z_SUN
from ..integrators.chain import Process
from ..processes import halo
from ..processes.feedback import E_SN_PER_STELLAR_MASS, energy_weight_density, energy_weight_unbinding, surface_density_loading
from ..processes.star_formation import time_freefall


def central_surface_density(f, star_formation, cfg):
    """Central gas surface density (Msun/pc^2) of the exponential disc for the frame's halo and gas; 0 with no disc or no gas."""
    r_d = scale_length_kpc(f.halo_mass, f.z, cfg) * getattr(star_formation, "size_factor", 1.0)
    ok = (r_d > 0) & (f.gas > 0)
    return np.where(ok, f.gas / (2 * np.pi * np.where(ok, r_d, 1.0e9) ** 2 * 1.0e6), 0.0)


class SurfaceDensityWind(Process):
    """Wind loading set by the gas surface density and metallicity, limited by the supernova energy."""
    name = "feedback"

    def __init__(self, feedback, star_formation, cfg, *, norm, sigma_slope, metal_slope=0.0, max_energy_fraction=0.3):
        self.feedback, self.star_formation, self.cfg = feedback, star_formation, cfg
        self.kw = dict(norm=norm, sigma_slope=sigma_slope, metal_slope=metal_slope, max_energy_fraction=max_energy_fraction)

    def __call__(self, f):
        self.feedback(f)
        resolved = f.halo_mass > 0
        has_gas = f.gas > 0
        z_gas = np.where(has_gas, f.gas_metals / np.where(has_gas, f.gas, 1.0), 0.0) / Z_SUN
        v_esc = halo.v_esc_cms(np.where(resolved, f.halo_mass, 1.0e9), f.z)
        eta = surface_density_loading(central_surface_density(f, self.star_formation, self.cfg), z_gas, v_esc, **self.kw)
        f.ML = np.where(resolved, eta, 0.0)


class SwitchingWind(Process):
    """Momentum-driven loading that rolls over to energy-driven: eta = (1 - w) eta_momentum + w eta_energy."""
    name = "feedback"

    def __init__(self, feedback, star_formation, cfg, *, mode, half=1.0, momentum_boost=1.0, coupling=0.3):
        """mode "momentum" or "energy" (no switch), "unbind" (half = q at w = 1/2) or "density" (half = Sigma_gas at w = 1/2)."""
        own = override(cfg, **{"sn.f_p": cfg.sn.f_p * momentum_boost, "sn.eps_fb": coupling})
        self.feedback, self.star_formation, self.cfg = feedback, star_formation, cfg
        self.mode, self.half, self.coupling = mode, half, coupling
        self.momentum, self.energy = MomentumDrivenWind(own), EnergyDrivenWind(own)

    def weight(self, f):
        if self.mode in ("momentum", "energy"):
            return np.full(f.halo_mass.shape, float(self.mode == "energy"))
        if self.mode == "density":
            return energy_weight_density(central_surface_density(f, self.star_formation, self.cfg), self.half)
        v2 = halo.v_esc_cms(np.where(f.halo_mass > 0, f.halo_mass, 1.0e9), f.z) ** 2
        supernovae = self.coupling * E_SN_PER_STELLAR_MASS * f.state.sfr[:, f.j - 1] * time_freefall(f.z)     # over a free-fall time
        return energy_weight_unbinding(supernovae, 0.5 * np.maximum(f.gas, 0.0) * v2, self.half)

    def __call__(self, f):
        self.feedback(f)
        w = self.weight(f)
        f.ML = (1 - w) * self.momentum.mass_loading(f.z, f.halo_mass) + w * self.energy.mass_loading(f.z, f.halo_mass)
