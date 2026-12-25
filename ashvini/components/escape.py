"""
Read-only diagnostic of processes.escape for the grid integrator: what f_esc and the two wind loadings would be for each halo and step.
It changes nothing in the Frame.

    diag = EscapeDiagnostic(cfg)
    integrator.edit_chain = lambda chain: chain.insert_before("gas_and_stars", diag)
    state, t = integrator.run(...)
    diag.record[j]["f_esc"]          # step j, one value per halo

The disc size is that of components/disc.py (cfg.disc spin and angular momentum ratio), whether or not the disc option is on.
"""
import numpy as np

from .disc import scale_length_kpc
from .wind_model import EnergyDrivenWind, MomentumDrivenWind
from ..constants import Msun_g, Z_SUN, kpc_cm
from ..integrators.chain import Process
from ..processes import escape, halo

HALF_MASS_IN_SCALE_LENGTHS = 1.678      # exponential disc


class EscapeDiagnostic(Process):
    name = "escape_diagnostic"

    def __init__(self, cfg, *, sigma_turb_kms=10.0, sound_speed_kms=10.0, b=0.5, energy_fraction=0.3):
        """energy_fraction: share of the supernova energy that leaves with an escaping remnant (about the Sedov-Taylor 0.3)."""
        self.cfg, self.energy_fraction = cfg, energy_fraction
        self.sigma_turb, self.sound_speed, self.b = sigma_turb_kms * 1.0e5, sound_speed_kms * 1.0e5, b
        self.momentum, self.energy = MomentumDrivenWind(cfg), EnergyDrivenWind(cfg)
        self.record = {}

    def evaluate(self, halo_mass, z, gas_mass, gas_metals, size_factor=1.0):
        """dict of arrays for these haloes: n_H, column, critical_column, width, f_esc, eta_momentum, eta_energy, eta."""
        halo_mass, gas_mass = np.asarray(halo_mass, dtype=float), np.asarray(gas_mass, dtype=float)
        resolved = halo_mass > 0
        safe = np.where(resolved, halo_mass, 1.0e9)
        R = np.where(resolved, scale_length_kpc(halo_mass, z, self.cfg), 0.0) * HALF_MASS_IN_SCALE_LENGTHS * size_factor * kpc_cm
        _, column, n_H = escape.disc_gas_state(gas_mass * Msun_g, R, halo.v_circ_cms(safe, z), self.sigma_turb)
        has_gas = column > 0
        Z_rel = np.where(has_gas, gas_metals / np.where(gas_mass > 0, gas_mass, 1.0), 0.0) / Z_SUN
        critical = np.where(has_gas, escape.critical_column(np.where(has_gas, n_H, 1.0), Z_rel), 0.0)
        width = np.broadcast_to(escape.column_width(escape.mach_number(self.sigma_turb, self.sound_speed), self.b), halo_mass.shape)
        f_esc = escape.escape_fraction(critical, column, width)
        v_esc = halo.v_esc_cms(safe, z)
        eta_m = np.where(resolved, self.momentum.mass_loading(z, halo_mass), 0.0)
        eta_e = np.where(resolved, self.energy.nu_SN * self.energy._per_supernova(v_esc, self.energy_fraction), 0.0)
        return {"n_H": n_H, "column": column, "critical_column": critical, "width": width, "f_esc": f_esc,
                "eta_momentum": eta_m, "eta_energy": eta_e, "eta": escape.mixed_loading(f_esc, eta_m, eta_e)}

    def __call__(self, f):
        self.record[f.j] = self.evaluate(f.halo_mass, f.z, f.gas, f.gas_metals)
