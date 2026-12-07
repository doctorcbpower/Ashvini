"""
Settings of the reservoir model, grouped by the part of the physics they control.

A ``ReservoirConfig`` is a frozen record of every switch and parameter. It can be printed, compared and hashed, and it is
what a run specification should store. The defaults are the revised model of the paper (conservative inflow, nuclear dark
matter, one flat cosmology). ``ReservoirConfig.from_kwargs`` builds one from the flat keyword arguments that
``run_reservoir_v2`` has always taken, so existing scripts and run specifications keep working.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from ..paper_reservoir import F_B_FIDUCIAL, LAMBDA_MEDIAN_FIDUCIAL, M_HOT_FIDUCIAL, PHI_COLDHOT_FIDUCIAL
from ..paper_reservoir_params import PAPER_PARAMS


@dataclass(frozen=True)
class Structure:
    """Where the galaxy and the nucleus are, and how much angular momentum the infalling gas has."""
    f_b: float = F_B_FIDUCIAL                      # cosmic baryon fraction
    lam_median: float = LAMBDA_MEDIAN_FIDUCIAL     # median halo spin parameter
    sigma_lnj: float = PAPER_PARAMS.sigma_lnj      # scatter of ln j about the median
    n_rd: float = PAPER_PARAMS.n_rd                # galaxy radius in disc scale lengths
    c_nfw: float = PAPER_PARAMS.c_nfw              # halo concentration
    R_nuc_pc: float = PAPER_PARAMS.R_nuc_pc        # nuclear radius (pc)
    dm_nuclear: bool = True                        # include NFW dark matter inside R_nuc in the nuclear enclosed mass
    f_deliv: float = 0.0                           # fraction of captured gas delivered to the nucleus whatever its j


@dataclass(frozen=True)
class Accretion:
    """Baryon inflow onto the halo."""
    inflow: str = "conservative"                   # 'conservative' (mass gained on the grid) or 'rate' (tabulated rate)
    hot_halo: str = "step"                         # 'step' (at M_hot) or 'correa18'
    M_hot: float = M_HOT_FIDUCIAL
    phi_coldhot: float = PHI_COLDHOT_FIDUCIAL
    hot_halo_options: dict | None = None           # keyword arguments of hot_halo_correa18.zeta_correa18


@dataclass(frozen=True)
class StarFormation:
    epsilon_sf: float = PAPER_PARAMS.epsilon_sf    # efficiency per free-fall time


@dataclass(frozen=True)
class BlackHole:
    epsilon: float | None = None                   # radiative efficiency; None takes the paper value
    eta_acc: float = PAPER_PARAMS.eta_acc          # free-fall feeding efficiency
    eddington_factor: float = 1.0                  # multiplies the Eddington cap
    seed_redshift: float | None = None             # plant the seed at this redshift; None: present from the first node
    feeding: str = "eta"                           # 'eta' or 'torque'
    eps_T: float = 0.5                             # torque normalisation
    torque_f_d: float = 1.0                        # disc fraction in the torque rate
    torque_unretained: str = "ignore"              # 'ignore', 'lose' or 'return'
    torque_retention: float = 0.05


@dataclass(frozen=True)
class Feedback:
    eta_sn_scale: float = PAPER_PARAMS.eta_sn_scale     # multiplies the supernova mass loading
    f_mom: float = PAPER_PARAMS.f_mom                   # AGN momentum coupling (0 switches the AGN wind off)
    agn_wind: str = "momentum"                          # 'momentum' or 'energy'
    eps_w: float = 0.05                                 # energy coupling in the energy mode


@dataclass(frozen=True)
class CoolingThreshold:
    """Off when every threshold is None."""
    T_vir_K: float | None = None
    mass: float | None = None
    reionised_below_z: float | None = None
    T_vir_reionised_K: float = 1.0e4
    mu: float = 1.22

    @property
    def active(self) -> bool:
        return self.T_vir_K is not None or self.mass is not None or self.reionised_below_z is not None


@dataclass(frozen=True)
class Numerics:
    n_sub: int = 1                                 # sub-steps of the consumption and feedback part of each step
    cosmology: object = "paper"                    # 'paper', a PaperCosmology, or None (frozen mixed cosmology)


@dataclass(frozen=True)
class ReservoirConfig:
    structure: Structure = field(default_factory=Structure)
    accretion: Accretion = field(default_factory=Accretion)
    star_formation: StarFormation = field(default_factory=StarFormation)
    black_hole: BlackHole = field(default_factory=BlackHole)
    feedback: Feedback = field(default_factory=Feedback)
    cooling: CoolingThreshold = field(default_factory=CoolingThreshold)
    numerics: Numerics = field(default_factory=Numerics)

    # flat keyword name -> (group, field name)
    _FLAT = {
        **{k: ("structure", k) for k in ("f_b", "lam_median", "sigma_lnj", "n_rd", "c_nfw", "R_nuc_pc", "dm_nuclear", "f_deliv")},
        **{k: ("accretion", k) for k in ("inflow", "hot_halo", "M_hot", "phi_coldhot", "hot_halo_options")},
        "epsilon_sf": ("star_formation", "epsilon_sf"),
        **{k: ("black_hole", k) for k in ("epsilon", "eta_acc", "eddington_factor", "seed_redshift", "feeding", "eps_T",
                                          "torque_f_d", "torque_unretained", "torque_retention")},
        **{k: ("feedback", k) for k in ("eta_sn_scale", "f_mom", "agn_wind", "eps_w")},
        "cooling_T_vir_K": ("cooling", "T_vir_K"), "cooling_mass": ("cooling", "mass"),
        "reionised_below_z": ("cooling", "reionised_below_z"), "cooling_T_vir_reionised_K": ("cooling", "T_vir_reionised_K"),
        "mu_cooling": ("cooling", "mu"),
        "n_sub": ("numerics", "n_sub"), "cosmology": ("numerics", "cosmology"),
    }

    @classmethod
    def from_kwargs(cls, **kwargs) -> "ReservoirConfig":
        """Build a config from the flat keyword arguments of ``run_reservoir_v2`` (any not given keep their defaults)."""
        groups: dict[str, dict] = {}
        for name, value in kwargs.items():
            if name not in cls._FLAT:
                raise TypeError(f"unknown reservoir setting {name!r}")
            group, field_name = cls._FLAT[name]
            groups.setdefault(group, {})[field_name] = value
        defaults = cls()
        changed = {group: dataclasses.replace(getattr(defaults, group), **values) for group, values in groups.items()}
        cfg = dataclasses.replace(defaults, **changed)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Refuse settings that make no sense, with the same messages as always."""
        a, s, b, f, n = self.accretion, self.structure, self.black_hole, self.feedback, self.numerics
        if a.inflow not in ("conservative", "rate"):
            raise ValueError("inflow must be 'conservative' or 'rate'")
        if a.hot_halo not in ("step", "correa18"):
            raise ValueError("hot_halo must be 'step' or 'correa18'")
        if not 0.0 <= s.f_deliv <= 1.0:
            raise ValueError("f_deliv must lie in [0, 1]")
        if not b.eddington_factor > 0.0:
            raise ValueError("eddington_factor must be positive")
        if f.agn_wind not in ("momentum", "energy"):
            raise ValueError("agn_wind must be 'momentum' or 'energy'")
        if not 0.0 < f.eps_w <= 1.0:
            raise ValueError("eps_w must lie in (0, 1]")
        if b.feeding not in ("eta", "torque"):
            raise ValueError("feeding must be 'eta' or 'torque'")
        if not b.eps_T >= 0.0:
            raise ValueError("eps_T must be non-negative")
        if not 0.0 < b.torque_f_d <= 1.0:
            raise ValueError("torque_f_d must lie in (0, 1]")
        if b.torque_unretained not in ("ignore", "lose", "return"):
            raise ValueError("torque_unretained must be 'ignore', 'lose' or 'return'")
        if not 0.0 < b.torque_retention <= 1.0:
            raise ValueError("torque_retention must lie in (0, 1]")
        if int(n.n_sub) < 1:
            raise ValueError("n_sub must be >= 1")
