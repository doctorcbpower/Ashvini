from pathlib import Path
from dataclasses import dataclass, asdict, field
import yaml


@dataclass
class ForaoisSourceParams:
    """
    basics.foraois in run_params.yaml -- only read when
    basics.tree_source is 'foraois'. Cosmology, dm_model,
    window_function_type etc. all live in the referenced foraois config
    file, not here; this only covers the tree-building call itself (see
    ashvini.trees.foraois_adapter.build_forest_live, which takes exactly these
    as arguments).
    """
    config: str          # path to a foraois YAML config, e.g. config/planck2018_camb.yml
    n_halos: int = 100
    z0: float = 5.0
    z_max: float = 20.0
    dz: float = 0.1
    m_res: float = None  # Msun; None -> foraois_adapter's default (1e-3 * mass_bin)
    backend: str = "numpy"
    seed: int = None

    def __post_init__(self):
        # PyYAML's safe_load only parses bare-exponent numbers (1e10, or
        # even 1.0e10 without an explicit +/- on the exponent) as floats
        # if they also have a decimal point *and* an explicit sign on the
        # exponent (e.g. 1.0e+10) -- a YAML 1.1 spec quirk. Plain "1e10"
        # or "1e2" silently comes back as a str, which then blows up the
        # first time it's used arithmetically (e.g. 1e-3 * mass_bin) --
        # coerced explicitly here rather than trusting every future caller
        # to defensively float()/int() it themselves.
        self.n_halos = int(self.n_halos)
        self.z0 = float(self.z0)
        self.z_max = float(self.z_max)
        self.dz = float(self.dz)
        if self.m_res is not None:
            self.m_res = float(self.m_res)
        if self.seed is not None:
            self.seed = int(self.seed)


@dataclass
class IOParams:
    mass_bin: float
    dir_out: str
    tree_source: str = "file"  # "file" (default, read tree_file) or "foraois" (generate live)
    tree_file: str = None
    foraois: ForaoisSourceParams = None

    def __post_init__(self):
        # See ForaoisSourceParams.__post_init__ -- same YAML bare-exponent
        # gotcha applies to mass_bin (e.g. "mass_bin: 1e10" in
        # run_params.yaml parses as the *string* '1e10', not a float).
        self.mass_bin = float(self.mass_bin)


@dataclass
class StarFormationParams:
    efficiency: float
    return_fraction: float = 0.0    # fraction of newly formed stellar mass returned to the gas at once (grid integrator only)


@dataclass
class SupernovaParams:
    type: str
    delay_time: float
    epsilon_p: float
    pi_fid: float
    # Supernova progenitor range and IMF: used only for the supernova rate in the dust destruction term
    # (the mass-loading factor above is a separate calibrated prescription).
    imf: str = "salpeter"
    m_sn_min: float = 8.0
    m_sn_max: float = 40.0
    # How long after forming the stars explode. "single_delay": every star explodes delay_time after it forms (the Ashvini model).
    # "stellar_lifetimes": each progenitor explodes after its own main-sequence lifetime (stellar_lifetimes, grid metallicity
    # lifetime_Z as a mass fraction), with the progenitor masses spread over the IMF in n_progenitor_masses
    # equal-probability bins. Only used when type is "delayed".
    delay_distribution: str = "single_delay"
    lifetime_Z: float = 0.002
    # multiplies every progenitor lifetime (1 = the tabulated lifetimes; 0 = instantaneous explosions). Used with delay_distribution "stellar_lifetimes".
    lifetime_scale: float = 1.0
    n_progenitor_masses: int = 400
    # How much gas the explosions remove. "ashvini": the calibrated mass loading epsilon_p, pi_fid above.
    # "momentum": each supernova removes f_p * p_SN / v_esc. "energy": each removes 2 eps_fb E_SN / v_esc^2.
    wind_model: str = "ashvini"
    # The "ashvini" loading is proportional to (1e11.5 Msun / M_h)^mass_slope * (9 / (1 + z))^redshift_slope (momentum-driven: 1/3
    # and 1/2; an energy-driven wind has mass_slope 2/3).
    # The "ashvini" loading also falls by a factor 4 (a smooth step, centred on 0.1 Z_sun) as the stars become enriched; False removes the step
    # (the factor is then 1, the metal-poor value).
    metallicity_step: bool = True
    mass_slope: float = 1.0 / 3.0
    redshift_slope: float = 0.5
    # "stellar_mass": eta_w = min(eta_max, max(0, eta_norm * (M_star / 1e10 Msun)^(-eta_p) - eta_c)), the form of Kravtsov & Manwadkar
    # (2022, eq. 34; Muratov et al. 2015). It depends on the stellar mass at the start of the step and not on redshift or halo mass.
    eta_norm: float = 3.6
    eta_p: float = 0.35
    eta_c: float = 4.5
    eta_max: float = 2000.0
    f_p: float = 1.0
    p_SN_msun_kms: float = 3.0e5   # momentum per supernova, Msun km/s
    eps_fb: float = 0.1            # fraction of the supernova energy that unbinds gas
    E_SN_erg: float = 1.0e51
    # Fewer, larger explosions: the number of supernovae per Msun of stars is the IMF's divided by this (1 = the IMF's number). The energy
    # and the momentum of one explosion are E_SN_erg and p_SN_msun_kms; raise E_SN_erg by the same factor to keep the energy per Msun.
    event_size_factor: float = 1.0


@dataclass
class ReionizationParams:
    UVB_enabled: bool
    z_reion: float
    gamma: float
    omega: float
    # "rate_dependent" (default): the suppression depends on the halo mass and its growth rate, and stops accretion while the
    # equilibrium baryon fraction is falling (docs/UV_SUPPRESSION_AUDIT.md). "equilibrium": the suppression of the
    # equilibrium baryon fraction at the halo mass and redshift alone (Okamoto et al. 2008; the form the reservoir model uses).
    form: str = "rate_dependent"


@dataclass
class MetalsParams:
    Z_IGM_Zsun: float  # metallicity of inflowing gas, in units of Z_sun (constants.Z_SUN, a mass fraction)
    Z_yield: float     # mass of metals returned per unit mass of stars formed (mass ratio, not Z_sun)
    # Event integrator: the fraction of an explosion's fresh metals and dust that leaves with its wind before mixing into the gas (0 = all mixes in).
    direct_loss_fraction: float = 0.0
    wind_enhancement: float = 1.0      # Z_wind / Z_gas for the supernova wind


@dataclass
class DustParams:
    m_swept: float
    dust_yield: float
    dust_alpha: float
    m_crit: float


@dataclass
class Pop3Seeding:
    enabled: bool
    z_min: float
    M_halo_min: float
    Z_gas_max_Zsun: float  # in units of Z_sun
    M_seed: float


@dataclass
class DirectCollapseSeeding:
    enabled: bool
    z_min: float
    M_halo_min: float
    Z_gas_max_Zsun: float  # in units of Z_sun
    M_seed: float


@dataclass
class HaloMassThresholdSeeding:
    enabled: bool
    M_halo_min: float
    M_seed: float


@dataclass
class SeedingParams:
    pop3: Pop3Seeding
    direct_collapse: DirectCollapseSeeding
    halo_mass_threshold: HaloMassThresholdSeeding


@dataclass
class SigmaFeedbackParams:
    """
    black_holes.sigma_feedback -- optional isothermal-sphere M-sigma
    self-regulation (King 2003, 2005; Power, Zubovas, Nayakshin & King 2011)
    replacing the constant eta_agn AGN wind coupling with one that switches
    on once M_BH crosses the self-regulation mass M_sigma(halo velocity
    dispersion). See ashvini.components.black_hole_pznk11.velocity_dispersion/
    m_sigma and ashvini.components.blackholes.coupling_switch, and MODELS.md's "AGN
    feedback" section for the equations. Off by default: enabled=False
    reproduces the prior constant-eta_agn behaviour exactly.
    """
    enabled: bool = False
    f_g: float = 0.16       # baryon fraction relative to dark matter (King 2003; PZNK11)
    kappa_es: float = None  # cm^2/g electron-scattering opacity; None -> sigma_thomson/m_p
    transition_width: float = 0.1  # dex width of the smooth M_BH/M_sigma switch

    # Hard growth cap at PZNK11's predicted M_BH ceiling (eq. 21-22):
    # M_sigma * (1 + 0.41*sigma_200/h(z)). The paper does not give an
    # explicit equation for *how* growth halts (their own words: "the most
    # unclear part of any theory") -- only this bound on the eventual
    # overshoot -- so a hard cutoff at the ceiling is a disclosed modelling
    # choice, not something read off the paper directly. See
    # black_hole_pznk11.growth_ceiling and MODELS.md's "AGN feedback"
    # section. Requires sigma_feedback.enabled=True (the cap without the
    # wind switch on is not a coherent self-regulation model). Off by
    # default: without it, sigma_feedback is a wind-strength switch only
    # (checked directly not to cap M_BH -- see
    # tests/test_sigma_feedback.py::test_sigma_feedback_wind_alone_does_not_cap_bh_growth_near_m_sigma).
    growth_cap_enabled: bool = False


@dataclass
class SlimDiskParams:
    """
    black_holes.slimdisk -- only read when black_holes.growth_model is
    "hobbs_slimdisk" (see ashvini.components.black_hole_slimdisk and
    MODELS.md). Ported from the 2026 "Differential Growth" paper's
    standalone prototype; see
    docs/2026_paper_session_code_catalogue.md for provenance.
    """
    eta_acc: float = 0.005       # nuclear accretion efficiency (dimensionless)
    R_nuc_pc: float = 100.0      # fixed nuclear radius for the free-fall estimate, pc
    compaction_boost: float = 1.0  # fixed Phi_hat multiplier (>=1); see module docstring re: no time-varying/stochastic version here
    r_crit: float = 8.0          # supply/standard-Eddington ratio threshold for the slim-disc cap to engage
    epsilon_f: float = 5.0e-4    # King (2003) energy-driven AGN wind coupling
    a_star: float = 0.5          # BH spin, via ashvini.processes.spin.epsilon_from_spin -> radiative efficiency epsilon


@dataclass
class BlackHoleParams:
    efficiency: float
    eta_agn: float
    seeding: SeedingParams
    eddington_multiplier: float = 1.0  # f_Edd: allows super-Eddington growth if > 1
    feedback_delay_time: float = 0.0   # Gyr; 0.0 = instantaneous AGN wind (default, matches prior behaviour)
    sigma_feedback: SigmaFeedbackParams = field(default_factory=SigmaFeedbackParams)
    # "pznk11_freefall" (default): the pre-existing model above (constant
    # free-fall time, hard eddington_multiplier cap, eta_agn/M-sigma
    # feedback). "hobbs_slimdisk": the 2026-paper alternative in
    # ashvini.components.black_hole_slimdisk (enclosed-mass free-fall,
    # graded r_crit cap, King 2003 energy-driven feedback) -- see
    # MODELS.md. Selecting "hobbs_slimdisk" does not change any default
    # behaviour under "pznk11_freefall".
    growth_model: str = "pznk11_freefall"
    # The AGN wind of the "pznk11_freefall" growth model. "mass_loading" (default): eta_agn Mdot_BH (with sigma_feedback, if enabled).
    # "msigma_energy": eta_agn Mdot_BH below the M-sigma mass, King (2003) energy-driven, 2 epsilon_f c^2 / sigma^2 Mdot_BH, above it
    # (the switch of sigma_feedback.transition_width; sigma_feedback.enabled stays off).
    wind_model: str = "mass_loading"
    epsilon_f: float = 5.0e-4          # coupling of the energy-driven wind, as a fraction of Mdot_BH c^2
    slimdisk: SlimDiskParams = field(default_factory=SlimDiskParams)


@dataclass
class EventParams:
    """
    events -- options of the event integrator (integrators/events.py) only; the grid integrator ignores them. Every option is
    off by default, so an event run without this section is the plain model. See MODELS.md, "Event integrator".
    """
    # cooling threshold: gas cannot form stars until the halo is massive and hot enough for its gas to cool
    cooling_T_vir_K: float = None        # virial temperature the halo must reach, K (None = no threshold)
    cooling_mass: float = None           # or: halo mass in Msun (a molecular-hydrogen cooling mass; replaces the temperature condition)
    reionised_below_z: float = None       # below this redshift (after reionisation) the halo must also reach cooling_T_vir_reionised_K (None = off)
    cooling_T_vir_reionised_K: float = 1.0e4
    # inflow lag: gas takes inflow_delay_in_crossing_times * r_vir / v_esc to reach the galaxy (a first-order store); 0 = at once
    inflow_delay_in_crossing_times: float = 0.0
    # recycling: this fraction of the gas each explosion removes falls back into the reservoir recycling_delay_in_crossing_times * r_vir / v_esc
    # later; recycling_fraction_Z is the fraction of the removed metals and dust that fall back (None = same as the gas)
    recycling_fraction: float = 0.0
    recycling_delay_in_crossing_times: float = 1.0
    recycling_fraction_Z: float = None
    # stored explosion energy: the energy of an explosion that finds less gas than it could unbind is kept (it decays over
    # stored_energy_loss_time_myr; .inf = never) and spent unbinding gas as it arrives, before it reaches the reservoir. None = off.
    # Needs supernova.wind_model "energy".
    stored_energy_loss_time_myr: float = None
    # reachable gas fraction: one explosion can reach at most this fraction of the gas in the reservoir
    reachable_gas_fraction: float = 1.0
    # change of coupling above a halo mass: in a halo of at least coupling_change_mass (Msun) at the time of the explosion the energy-driven wind uses
    # eps_fb_above_change_mass instead of supernova.eps_fb (SNe confined in massive minihaloes). None = off. Needs wind model "energy".
    coupling_change_mass: float = None
    eps_fb_above_change_mass: float = 0.0
    # wind travel time: the gas an explosion will remove is fixed at the explosion, but leaves the reservoir
    # wind_delay_in_crossing_times * r_vir / v_esc later (gas stays available for star formation meanwhile); 0 = at once
    wind_delay_in_crossing_times: float = 0.0
    # Diagnostics, off in every model: clip_reservoir False lets an explosion remove its full wind demand even when the reservoir holds less
    # (the gas goes negative and is paid back by later supply); linear_signed True also forms stars from negative gas ("negative stars", whose
    # explosions carry weight -1), so the whole system is linear in the gas. They test what the clipping does to the sampled-against-smooth offset.
    clip_reservoir: bool = True
    linear_signed: bool = False


@dataclass
class DiscParams:
    """
    disc -- gives the gas a disc size, and lets only the part of the gas whose surface density is high enough form stars
    (components/disc.py). Off by default: the gas is then one bulk reservoir. The disc is exponential, with scale length
    R_d = angular_momentum_ratio * spin_parameter * R_vir / sqrt(2) (Mo, Mao & White 1998 without the corrections for
    the halo concentration and the disc's pull on the halo). Gas inside the radius where its surface density falls to
    critical_surface_density_Msun_pc2 forms stars at the usual rate; gas outside forms none. star_formation_law can instead
    set the rate from the disc itself (the Schmidt-Kennicutt relation), which has no threshold.
    """
    enabled: bool = False
    spin_parameter: float = 0.035               # halo spin lambda (median about 0.035), constant in time
    angular_momentum_ratio: float = 1.0         # j_d / m_d: the disc's share of the halo's angular momentum over its share of the mass
    critical_surface_density_Msun_pc2: float = 5.0   # gas below this surface density forms no stars; 0 = no threshold
    # The star formation law used when the disc is enabled:
    #   "halo_free_fall"        the usual rate (sf.efficiency per halo free-fall time) on the gas above the critical surface density
    #   "schmidt_kennicutt"     Sigma_SFR = A * Sigma_gas^N over the exponential disc (Kennicutt 1998)
    # (A rate of efficiency * M_gas / t_disc, with t_disc = R_d / V_c the disc's dynamical time, is not an option: for a disc
    # whose size is a fixed fraction of the virial radius it is exactly the usual rate with a rescaled efficiency, see MODELS.md.)
    star_formation_law: str = "halo_free_fall"
    #   "molecular"             SFR = M_H2 / h2_depletion_time_Gyr, Gnedin & Draine (2014) H2 (grid integrator only)
    h2_depletion_time_Gyr: float = 2.5
    self_shielding_Msun_pc2: float = 0.2    # gas below this surface density is ionised and holds no H2
    dust_to_metals: float = 0.5             # D_MW = dust_to_metals * Z_gas / Z_sun in the H2 model
    schmidt_kennicutt_normalisation: float = 2.5e-4     # A in Msun/yr/kpc^2 for Sigma_gas in Msun/pc^2
    schmidt_kennicutt_slope: float = 1.4                # N


@dataclass
class AccretionParams:
    """
    accretion -- how the halo's growth reaches the galaxy. The growth rate passed to the grid integrator goes through a store that
    empties on ``smoothing_t_dyn`` times the halo dynamical time, R_200 / V_200 = 1 / (10 H(z)) (processes/accretion.py). 0: no
    smoothing, the rate is used as given.
    """

    smoothing_t_dyn: float = 0.5
    preventive_factor: float = 1.0      # multiplies the gas inflow at every mass and redshift
    hot_mass_Msun: float = None         # inflow falls off above this halo mass (processes.accretion.cold_hot_mode_suppression); None: off
    hot_sharpness: float = 4.0


@dataclass
class Params:
    io: IOParams
    sf: StarFormationParams
    sn: SupernovaParams
    reion: ReionizationParams
    metals: MetalsParams
    dust: DustParams
    bh: BlackHoleParams
    events: EventParams = field(default_factory=EventParams)
    disc: DiscParams = field(default_factory=DiscParams)
    accretion: AccretionParams = field(default_factory=AccretionParams)


def _reject_legacy_keys(raw):
    """Keys whose meaning or unit changed: fail loudly rather than reinterpret an old file silently."""
    if "Z_IGM" in raw.get("metallicity", {}):
        raise ValueError("metallicity.Z_IGM is no longer accepted: it was documented in Z_sun units but used as a mass "
                         "fraction. Use metallicity.Z_IGM_Zsun (units of Z_sun; mass fraction = value * Z_SUN).")
    if "dust_gamma" in raw.get("dust", {}):
        raise ValueError("dust.dust_gamma is no longer accepted: the supernova rate in the dust destruction term is now "
                         "nu_SN * SFR with nu_SN computed from supernova.imf, m_sn_min and m_sn_max.")
    seeding = raw.get("black_holes", {}).get("seeding", {})
    for channel, d in seeding.items():
        if "Z_gas_max" in d:
            raise ValueError(f"black_holes.seeding.{channel}.Z_gas_max is no longer accepted: use Z_gas_max_Zsun "
                             "(units of Z_sun).")


def load_params(config_file=None) -> Params:
    """
    config_file : str or Path, optional
        Defaults to the project root's run_params.yaml (the normal case,
        used by the module-level PARAMS below). Overridable for testing
        config-parsing logic against a temporary file without touching the
        real one.
    """
    if config_file is None:
        root = Path(__file__).resolve().parents[1]
        config_file = root / "run_params.yaml"
    raw = yaml.safe_load(Path(config_file).read_text())

    _reject_legacy_keys(raw)

    basics = dict(raw["basics"])
    foraois_raw = basics.pop("foraois", None)

    params = Params(
        io=IOParams(
            **basics,
            foraois=ForaoisSourceParams(**foraois_raw) if foraois_raw else None,
        ),
        sf=StarFormationParams(**raw["star_formation"]),
        sn=SupernovaParams(**raw["supernova"]),
        reion=ReionizationParams(**raw["reionization"]),
        metals=MetalsParams(**raw["metallicity"]),
        dust=DustParams(**raw["dust"]),
        events=EventParams(**raw.get("events", {})),
        disc=DiscParams(**raw.get("disc", {})),
        accretion=AccretionParams(**raw.get("accretion", {})),
        bh=BlackHoleParams(
            efficiency=raw["black_holes"]["efficiency"],
            eta_agn=raw["black_holes"]["eta_agn"],
            eddington_multiplier=raw["black_holes"].get("eddington_multiplier", 1.0),
            feedback_delay_time=raw["black_holes"].get("feedback_delay_time", 0.0),
            sigma_feedback=SigmaFeedbackParams(**raw["black_holes"].get("sigma_feedback", {})),
            growth_model=raw["black_holes"].get("growth_model", "pznk11_freefall"),
            wind_model=raw["black_holes"].get("wind_model", "mass_loading"),
            epsilon_f=raw["black_holes"].get("epsilon_f", 5.0e-4),
            slimdisk=SlimDiskParams(**raw["black_holes"].get("slimdisk", {})),
            seeding=SeedingParams(
                pop3=Pop3Seeding(**raw["black_holes"]["seeding"]["pop3"]),
                direct_collapse=DirectCollapseSeeding(
                    **raw["black_holes"]["seeding"]["direct_collapse"]
                ),
                halo_mass_threshold=HaloMassThresholdSeeding(
                    **raw["black_holes"]["seeding"]["halo_mass_threshold"]
                ),
            ),
        ),
    )

    return params


def print_config(params: Params):
    print("\n Loaded simulation parameters:\n")

    def section(title, d):
        print(f"\n[{title}]")
        for k, v in d.items():
            print(f"  {k:<16} : {v}")

    section("Basics", asdict(params.io))
    section("Star Formation", asdict(params.sf))
    section("Supernova Feedback", asdict(params.sn))
    section("Reionization", asdict(params.reion))
    section("Metals", asdict(params.metals))
    section("Dust", asdict(params.dust))
    section("Black Holes", asdict(params.bh))
    section("Event integrator", asdict(params.events))
    section("Disc", asdict(params.disc))
    section("Accretion", asdict(params.accretion))

    from .constants import Z_SUN
    from .processes.imf import nu_SN
    print("\n[Resolved units]")
    print(f"  Z_sun (mass fraction)        : {Z_SUN}")
    print(f"  Z_IGM                        : {params.metals.Z_IGM_Zsun} Zsun = {params.metals.Z_IGM_Zsun * Z_SUN:.3e} (mass fraction)")
    s = params.bh.seeding
    print(f"  pop3 Z_gas_max               : {s.pop3.Z_gas_max_Zsun} Zsun = {s.pop3.Z_gas_max_Zsun * Z_SUN:.3e} (mass fraction)")
    print(f"  direct_collapse Z_gas_max    : {s.direct_collapse.Z_gas_max_Zsun} Zsun = {s.direct_collapse.Z_gas_max_Zsun * Z_SUN:.3e} (mass fraction)")
    nu = nu_SN(params.sn.imf, params.sn.m_sn_min, params.sn.m_sn_max)
    print(f"  nu_SN ({params.sn.imf}, {params.sn.m_sn_min}-{params.sn.m_sn_max} Msun) : {nu:.4e} per Msun formed")


PARAMS = load_params()
