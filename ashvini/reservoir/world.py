"""
Everything about a run that does not change from step to step: the halo histories, the time grid, the cosmology and the
constants derived from the settings.

The inputs of a run are in solar masses, Gyr and parsecs. ``build_world`` converts them once to CGS (g, s, cm), the units the
model works in, and keeps the inputs as given (``halo_mass_msun``, ``cosmic_time_gyr``) so that they can be returned unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import Gyr_s, Msun_g, pc_cm
from ..cosmology import MENON_POWER_2024, FlatLCDM
from ..paper_reservoir_params import PAPER_PARAMS
from ..processes.black_holes import eddington_rate_per_unit_mass
from ..utils import time_at_z as _time_at_z_planck18
from .config import ReservoirConfig
from .cosmology import PaperCosmology


@dataclass
class World:
    cfg: ReservoirConfig
    halo_mass: np.ndarray              # (n_halos, n_nodes) g
    redshift: np.ndarray               # (n_nodes,)
    cosmic_time: np.ndarray            # (n_nodes,) s
    seed_mass: np.ndarray              # (n_halos,) g
    tabulated_growth_rate: np.ndarray | None   # (n_halos, n_nodes) g/s, only for inflow='rate'
    halo_mass_msun: np.ndarray         # the inputs as given, for the returned results
    cosmic_time_gyr: np.ndarray
    cosmology: PaperCosmology | None   # None: the frozen mixture of Planck18 tables and H0 = 67.8
    halo_cosmology: FlatLCDM           # cosmology of the halo structure (R_vir, V_vir); H0 = 67.8 when cosmology is None
    epsilon: float                     # radiative efficiency of the black hole
    kappa_edd: float                   # Eddington growth rate per unit mass, 1/s
    R_nuc_cm: float

    @property
    def n_halos(self) -> int:
        return self.halo_mass.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.halo_mass.shape[1]


def build_world(cfg: ReservoirConfig, halo_mass, redshift, seed_mass, halo_growth_rate=None) -> World:
    """Arrange the inputs of a run and the quantities derived from the settings."""
    cfg.validate()
    cosmology = cfg.numerics.cosmology
    if cosmology == "paper":
        cosmology = PaperCosmology()
    halo_mass = np.atleast_2d(np.asarray(halo_mass, dtype=float))
    redshift = np.asarray(redshift, dtype=float)
    cosmic_time_gyr = _time_at_z_planck18(redshift) if cosmology is None else cosmology.time_at_z(redshift)
    if cfg.accretion.inflow == "rate":
        if halo_growth_rate is None:
            raise ValueError("inflow='rate' needs halo_growth_rate (Msun/Gyr), e.g. from paper_reservoir.grumpy_halo_growth_rate")
        halo_growth_rate = np.atleast_2d(np.asarray(halo_growth_rate, dtype=float)) * (Msun_g / Gyr_s)     # Msun/Gyr -> g/s
    epsilon = PAPER_PARAMS.epsilon if cfg.black_hole.epsilon is None else cfg.black_hole.epsilon
    return World(
        cfg=cfg, halo_mass=halo_mass * Msun_g, redshift=redshift, cosmic_time=cosmic_time_gyr * Gyr_s,
        seed_mass=np.broadcast_to(np.asarray(seed_mass, dtype=float), (halo_mass.shape[0],)) * Msun_g,
        tabulated_growth_rate=halo_growth_rate, cosmology=cosmology,
        halo_mass_msun=halo_mass, cosmic_time_gyr=cosmic_time_gyr,
        halo_cosmology=MENON_POWER_2024 if cosmology is None else cosmology,
        epsilon=epsilon,
        kappa_edd=eddington_rate_per_unit_mass(epsilon) * cfg.black_hole.eddington_factor,
        R_nuc_cm=cfg.structure.R_nuc_pc * pc_cm,
    )
