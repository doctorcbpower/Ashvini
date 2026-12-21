"""
The nuclear reservoir model: galaxy and nuclear gas reservoirs fed by angular-momentum selection, a growing black hole, and the
critical seed mass, written out as one loop.

Everything physical is an Ashvini function (``ashvini.processes``, ``ashvini.cosmology``, ``ashvini.constants``). This file
holds only what is particular to this model: the parameter values, the order in which the processes are called, and what is
recorded for the plots. Read ``run`` from top to bottom. One time step does, in order,

    1. accretion      baryons arrive on the halo, coupled to its growth
    2. capture        the part of them with low enough angular momentum settles in the galaxy
    3. nucleus        the part of the galaxy gas with lower angular momentum still reaches the nucleus
    4. consumption    star formation and black hole growth draw on the gas (each reservoir shares what it has between its
                      demands), then supernova and AGN winds remove gas in proportion to the gas mass
                      (repeated ``n_sub`` times per step; once by default)

and records the state at the end of the step. The winds of a step are driven by the stars and black hole growth of that step, so
they come last. The hot halo reservoir (``hot_reservoir``) is part of step 1; metals and dust would be further calls in this loop.

Units. Inputs and results are in Msun, Gyr and pc (halo masses, seed mass, times, rates in Msun/Gyr). Inside ``run`` everything
is CGS, as in ``ashvini.processes``; the conversion is done once, at the top and at the bottom.

Parameters. ``PARAMETERS`` below is a plain dictionary of every setting with its default. ``run(..., **overrides)`` changes any of
them by name and refuses names that are not in it. The run specifications of ``papers/hzbh`` store the overrides, and
the defaults are filled in from here, so editing a default here changes the hash of every specification.
"""
from __future__ import annotations

import numpy as np

from ..components import reionization
from .. import supernovae_feedback, utils
from ..constants import Gyr_s, MU_NEUTRAL, Msun_g, pc_cm
from ..cosmology import MENON_POWER_2024, PLANCK18
from ..fiducial_parameters import FIDUCIAL
from ..processes import accretion, angular_momentum as amom, black_holes as bh_proc, feedback
from ..processes import halo_structure as hs
from ..processes.halo_growth import smooth_halo_growth_rate
from ..processes.budget import settle, sharing_factor
from ..processes.cooling import cooled_mass, cooling_halo_mass_threshold, hot_gas_cooling_timescale
from ..processes.free_fall import free_fall_time, inverse_free_fall_time
from ..processes.star_formation import star_formation_demand

# ---------------------------------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------------------------------
PARAMETERS = dict(
    # halo structure and angular momentum of the infalling gas
    f_b=FIDUCIAL.f_b,                   # cosmic baryon fraction
    lam_median=FIDUCIAL.lam_median,  # median halo spin parameter
    sigma_lnj=FIDUCIAL.sigma_lnj,   # scatter of ln j about the median
    n_rd=FIDUCIAL.n_rd,             # galaxy radius in disc scale lengths
    c_nfw=FIDUCIAL.c_nfw,           # halo concentration
    R_nuc_pc=FIDUCIAL.R_nuc_pc,     # nuclear radius (pc)
    dm_nuclear=True,                    # include the NFW dark matter inside R_nuc in the nuclear enclosed mass
    f_deliv=0.0,                        # fraction of the gas that passes the galaxy cut delivered to the nucleus whatever its j
    # accretion onto the halo
    inflow="conservative",              # 'conservative' (halo mass gained on the grid) or 'rate' (halo_growth_rate, Msun/Gyr, default the smooth mean rate)
    hot_halo="step",                    # cold-mode fraction: 'step' (at M_hot) or 'correa18' (Correa et al. 2018)
    M_hot=FIDUCIAL.M_hot,               # step: transition mass
    phi_coldhot=FIDUCIAL.phi_coldhot,   # step: sharpness
    hot_halo_options=None,              # correa18: dict of keywords of hot_halo_correa18.zeta_correa18
    # hot halo reservoir. None: the cold-mode factor above multiplies the inflow and the rest is lost (the reproduced model).
    # 'fraction' or 'cooling_time': the share of the inflow that is not cold (1 - the 'step' cold fraction) is stored as hot gas
    # and reaches the galaxy by cooling, a fixed fraction per dynamical time or on max(t_cool, t_dyn). Needs hot_halo='step'.
    hot_reservoir=None,
    eta_cool=1.0,                       # 'fraction': fraction of the hot gas that reaches the galaxy per halo dynamical time
    Z_hot=0.1,                          # 'cooling_time': metallicity of the hot gas (solar units)
    # star formation
    epsilon_sf=FIDUCIAL.epsilon_sf,  # efficiency per free-fall time
    # black hole
    epsilon=None,                       # radiative efficiency; None takes the paper value
    eta_acc=FIDUCIAL.eta_acc,       # 'eta' feeding: fraction of the nuclear gas per free-fall time
    eddington_factor=1.0,               # multiplies the Eddington cap
    seed_trigger="first_nuclear_stars",  # when the seed is planted: 'first_nuclear_stars' (at the start of the first step after
                                        # the nuclear region has formed stars), 'redshift' (at seed_redshift) or 'start' (present
                                        # from the first node, the earlier behaviour). Before it there is no black hole and no AGN wind.
    seed_redshift=None,                 # the redshift of planting for seed_trigger='redshift'
    feeding="eta",                      # 'eta' (eta_acc M_nuc / t_ff) or 'torque' (Hopkins & Quataert 2011, Angles-Alcazar+2017)
    eps_T=0.5,                          # torque normalisation
    torque_f_d=1.0,                     # torque: disc fraction
    torque_unretained="ignore",         # torque: inflow the hole does not keep : 'ignore', 'lose' (counted as outflow) or 'return' to the galaxy
    torque_retention=0.05,              # torque: retention, used only for that unretained gas
    # feedback
    eta_sn_scale=FIDUCIAL.eta_sn_scale,   # multiplies the supernova mass loading
    f_mom=FIDUCIAL.f_mom,           # AGN momentum coupling (0 switches the AGN wind off)
    agn_wind="momentum",                # 'momentum' (King 2003) or 'energy' (energy-conserving)
    eps_w=0.05,                         # energy mode: fraction of the luminosity coupled to the wind
    # cooling threshold: below it gas still arrives and is captured, but there is no star formation and no black hole
    # accretion, and the gas is kept until the halo can cool. Off only if cooling_T_vir_K, cooling_mass and reionised_below_z
    # are all None.
    cooling_T_vir_K=1.0e4,              # virial temperature threshold (K): atomic cooling. None: no threshold (the earlier behaviour)
    cooling_mass=None,                  # halo mass threshold (Msun); replaces the temperature condition
    reionised_below_z=None,             # below this redshift the further condition T_vir >= cooling_T_vir_reionised_K applies
    cooling_T_vir_reionised_K=1.0e4,
    mu_cooling=MU_NEUTRAL,              # mean molecular weight in T_vir (neutral gas)
    # numerics and cosmology
    n_sub=1,                            # sub-steps of the consumption and feedback part of each step
    cosmology="menon_power_2024",       # 'menon_power_2024' (one flat cosmology throughout), None (Planck18 tables for time and
                                        # H(z) in the AGN wind, H0 = 67.8 for the halo structure: the frozen mixture), or an
                                        # object from ashvini.cosmology. ``redshift`` must be a grid made in that cosmology.
)


def _check(p: dict) -> None:
    """Refuse settings that make no sense."""
    if p["inflow"] not in ("conservative", "rate"):
        raise ValueError("inflow must be 'conservative' or 'rate'")
    if p["hot_halo"] not in ("step", "correa18"):
        raise ValueError("hot_halo must be 'step' or 'correa18'")
    if p["hot_reservoir"] not in (None, "fraction", "cooling_time"):
        raise ValueError("hot_reservoir must be None, 'fraction' or 'cooling_time'")
    if p["hot_reservoir"] is not None and p["hot_halo"] != "step":
        raise ValueError("a hot reservoir replaces the cold-mode factor, so it needs hot_halo='step' for the cold fraction")
    if not p["eta_cool"] > 0.0:
        raise ValueError("eta_cool must be positive")
    if not p["Z_hot"] >= 0.0:
        raise ValueError("Z_hot must be non-negative")
    if p["seed_trigger"] not in ("first_nuclear_stars", "redshift", "start"):
        raise ValueError("seed_trigger must be 'first_nuclear_stars', 'redshift' or 'start'")
    if p["seed_trigger"] == "redshift" and p["seed_redshift"] is None:
        raise ValueError("seed_trigger='redshift' needs seed_redshift")
    if not 0.0 <= p["f_deliv"] <= 1.0:
        raise ValueError("f_deliv must lie in [0, 1]")
    if not p["eddington_factor"] > 0.0:
        raise ValueError("eddington_factor must be positive")
    if p["agn_wind"] not in ("momentum", "energy"):
        raise ValueError("agn_wind must be 'momentum' or 'energy'")
    if not 0.0 < p["eps_w"] <= 1.0:
        raise ValueError("eps_w must lie in (0, 1]")
    if p["feeding"] not in ("eta", "torque"):
        raise ValueError("feeding must be 'eta' or 'torque'")
    if not p["eps_T"] >= 0.0:
        raise ValueError("eps_T must be non-negative")
    if not 0.0 < p["torque_f_d"] <= 1.0:
        raise ValueError("torque_f_d must lie in (0, 1]")
    if p["torque_unretained"] not in ("ignore", "lose", "return"):
        raise ValueError("torque_unretained must be 'ignore', 'lose' or 'return'")
    if not 0.0 < p["torque_retention"] <= 1.0:
        raise ValueError("torque_retention must lie in (0, 1]")
    if int(p["n_sub"]) < 1:
        raise ValueError("n_sub must be >= 1")


def _cosmology(name):
    """The cosmology object for ``cosmology``; None means the frozen mixture (Planck18 tables with H0 = 67.8 for the halo)."""
    if name is None:
        return None
    if name in ("menon_power_2024", "paper"):
        return MENON_POWER_2024
    return name


# The switches that give the first version of this model: no dark matter in the nuclear enclosed mass, inflow from a tabulated
# growth rate, the Planck18 time and H(z) with the halo structure at H0 = 67.8, the black hole present from the first node, and no
# cooling threshold. ``run(..., **LEGACY)`` reproduces that version to round-off; the defaults above are the revised model.
LEGACY = dict(dm_nuclear=False, inflow="rate", cosmology=None, seed_trigger="start", cooling_T_vir_K=None)


# ---------------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------------
def run(halo_mass, redshift, seed_mass, halo_growth_rate=None, **overrides) -> dict:
    """
    Integrate the model along halo mass histories.

    halo_mass : (n_halos, n_nodes) halo mass at each node (Msun); redshift : (n_nodes,) descending; seed_mass : black hole seed
    mass (Msun), one value or one per halo; halo_growth_rate (Msun/Gyr) only for inflow='rate'. ``overrides`` are names from
    ``PARAMETERS``.

    Returns a dictionary of arrays: the history of each reservoir (``bh_mass``, ``gas_gal``, ``gas_nuc``, ``gas_unavailable``,
    ``stars_gal``, ``stars_nuc`` and the sums ``gas_mass``, ``stars_mass``; Msun), the rates (``mdot_in``, ``mdot_out``,
    ``sfr_gal``, ``sfr_nuc``, ``A_bh``; Msun/Gyr), the free-fall times (Gyr), flags for steps limited by the gas supply, and the
    baryon budget (``baryon_residual``, ``cum_in``, ``halo_gain``, ``budget_ratio``).
    """
    unknown = sorted(set(overrides) - set(PARAMETERS))
    if unknown:
        raise TypeError(f"run() has no parameter(s) {unknown}")
    p = {**PARAMETERS, **overrides}
    _check(p)
    n_sub = int(p["n_sub"])

    # ---- inputs, converted to CGS ---------------------------------------------------------------------------------------
    cosmology = _cosmology(p["cosmology"])
    halo_cosmology = MENON_POWER_2024 if cosmology is None else cosmology     # used for R_vir, V_vir and T_vir
    z = np.asarray(redshift, dtype=float)
    t_gyr = (PLANCK18 if cosmology is None else cosmology).time_at_z(z)
    t = t_gyr * Gyr_s                                                      # s
    halo_msun = np.atleast_2d(np.asarray(halo_mass, dtype=float))
    M = halo_msun * Msun_g                                                 # g, (n_halos, n_nodes)
    N, n = M.shape
    seed = np.broadcast_to(np.asarray(seed_mass, dtype=float), (N,)) * Msun_g
    if p["inflow"] == "rate":
        if halo_growth_rate is None:        # no tree-based rate given: the smooth mean rate of the halo's own mass history
            halo_growth_rate = smooth_halo_growth_rate(halo_msun, z)
        rate_tab = np.atleast_2d(np.asarray(halo_growth_rate, dtype=float)) * (Msun_g / Gyr_s)       # g/s
    epsilon = FIDUCIAL.epsilon if p["epsilon"] is None else p["epsilon"]
    kappa_edd = bh_proc.eddington_rate_per_unit_mass(epsilon) * p["eddington_factor"]              # 1/s
    R_nuc = p["R_nuc_pc"] * pc_cm                                                                  # cm
    f_b = p["f_b"]
    cooling_on = any(p[k] is not None for k in ("cooling_T_vir_K", "cooling_mass", "reionised_below_z"))

    # ---- what the run keeps ----------------------------------------------------------------------------------------------
    names = ("bh", "gas_gal", "gas_nuc", "gas_un", "stars_gal", "stars_nuc", "mdot_in", "mdot_out", "mdot_out_sn", "A_bh",
             "sfr_gal", "sfr_nuc", "gas_hot", "mdot_cool", "t_ff_gal", "t_ff_nuc", "wind_demand", "wind_taken_agn", "wind_taken_sn", "transfer_nuc")
    H = {name: np.zeros((N, n)) for name in names}                         # history, one column per node
    limiter_nuc, limiter_gal, wind_cap = (np.zeros((N, n), dtype=bool) for _ in range(3))
    # memory of the gas that has arrived, one column per arrival step (the cohort); see processes.angular_momentum
    c_m = np.zeros((N, n))                                                 # gas of each cohort still in the galaxy reservoir
    c_ln_jmed = np.zeros((N, n))                                           # ln of the cohort's median j when it arrived
    c_F_up = np.zeros((N, n))                                              # fraction of its j distribution below the galaxy cut
    c_F_cur = np.zeros((N, n))                                             # fraction below the nuclear cut reached so far
    c_cut = np.full((N, n), -np.inf)                                       # the nuclear cut itself, ln j; it never decreases
    cum_in, cum_out, halo_gain, halo_clipped = (np.zeros(N) for _ in range(4))      # running totals (g)

    # The seed is planted per halo, at the start of a step, when its trigger first holds. Before that the halo has no black hole.
    planted = np.zeros(N, dtype=bool)
    z_planted = np.full(N, np.nan)
    if p["seed_trigger"] == "start":
        H["bh"][:, 0] = seed
        planted[:] = True
        z_planted[:] = z[0]

    for j in range(1, n):
        k = j - 1
        dt = t[j] - t[k]                                                   # s
        z_mid = 0.5 * (z[k] + z[j])

        # ---- the halo during this step ----------------------------------------------------------------------------------
        hm = M[:, k]
        has_halo = hm > 0
        R_vir, V_vir = hs.virial_radius_velocity(np.where(has_halo, hm, Msun_g), z_mid, halo_cosmology)
        R_gal = hs.galaxy_radius(R_vir, p["n_rd"], p["lam_median"])
        M_dm_gal = hs.nfw_dark_matter_mass(hm, R_gal / R_vir, p["c_nfw"], f_b)               # NFW dark matter inside R_gal
        M_dm_nuc = hs.nfw_dark_matter_mass(hm, R_nuc / R_vir, p["c_nfw"], f_b) if p["dm_nuclear"] else 0.0
        can_cool = None                                                    # 1.0 where the halo can cool, 0.0 where not
        if cooling_on:
            can_cool = cooling_halo_mass_threshold(
                hm, z_mid, halo_cosmology, T_vir_K=p["cooling_T_vir_K"],
                mass=None if p["cooling_mass"] is None else p["cooling_mass"] * Msun_g,
                reionised_below_z=p["reionised_below_z"], T_vir_reionised_K=p["cooling_T_vir_reionised_K"], mu=p["mu_cooling"])

        # state at the start of the step, after the seed is planted where its trigger now holds
        gn0, gg0, sn0, sg0 = H["gas_nuc"][:, k], H["gas_gal"][:, k], H["stars_nuc"][:, k], H["stars_gal"][:, k]
        if p["seed_trigger"] == "first_nuclear_stars":
            plant = ~planted & (sn0 > 0.0)
        elif p["seed_trigger"] == "redshift":
            plant = ~planted & (z[k] <= p["seed_redshift"])
        else:
            plant = np.zeros(N, dtype=bool)
        H["bh"][plant, k] = seed[plant]
        planted |= plant
        z_planted[plant] = z[k]
        bh0 = H["bh"][:, k]

        # ---- 1. accretion onto the halo ---------------------------------------------------------------------------------
        tabulated = rate_tab[:, k] if p["inflow"] == "rate" else None
        growth_rate, gained, clipped = accretion.halo_growth_this_step(hm, M[:, j], dt, p["inflow"], tabulated)
        halo_gain += gained
        halo_clipped += clipped
        zeta_uv = reionization.uv_suppression_equilibrium(np.full(N, z_mid), hm / Msun_g)
        if p["hot_reservoir"] is None:
            # the cold-mode factor multiplies the inflow; what is not cold never arrives
            zeta_cold = accretion.cold_mode_fraction(
                hm, growth_rate, z_mid, hot_halo=p["hot_halo"], M_hot=p["M_hot"], phi_coldhot=p["phi_coldhot"],
                correa18_options=p["hot_halo_options"], cosmology=halo_cosmology)
            inflow_rate = accretion.baryon_inflow_rate(growth_rate, zeta_uv, f_b, zeta_cold)
            fresh = inflow_rate * dt                                       # baryons that reach the galaxy this step (g)
        else:
            # all the baryons that arrive on the halo; the cold fraction goes straight to the galaxy, the rest is stored as
            # hot gas, and the gas that was already hot cools on its timescale (from the state at the start of the step)
            inflow_rate = accretion.baryon_inflow_rate(growth_rate, zeta_uv, f_b, 1.0)
            f_cold = accretion.cold_mode_fraction(
                hm, growth_rate, z_mid, hot_halo="step", M_hot=p["M_hot"], phi_coldhot=p["phi_coldhot"],
                correa18_options=None, cosmology=halo_cosmology)
            hot0 = H["gas_hot"][:, k]
            t_reach = hot_gas_cooling_timescale(p["hot_reservoir"], hot0, R_vir, V_vir, p["eta_cool"], p["Z_hot"])
            cooled = cooled_mass(hot0, t_reach, dt)
            H["gas_hot"][:, j] = hot0 + inflow_rate * dt * (1.0 - f_cold) - cooled
            H["mdot_cool"][:, j] = cooled / dt
            fresh = inflow_rate * dt * f_cold + cooled
        H["mdot_in"][:, j] = inflow_rate
        cum_in += inflow_rate * dt

        # ---- 2. capture in the galaxy -----------------------------------------------------------------------------------
        # The cohort that arrived this step: the fraction with j below the galaxy threshold is captured, the rest stays in the
        # halo. A fraction f_deliv of the captured gas goes straight to the nucleus.
        c_ln_jmed[:, k] = amom.ln_median_j(hm, z_mid, p["lam_median"], halo_cosmology)
        ln_j_gal = amom.ln_j_threshold(M_dm_gal + bh0 + gn0 + gg0 + sn0 + sg0, R_gal, has_halo)
        f_gal = amom.captured_fraction(ln_j_gal, c_ln_jmed[:, k], p["sigma_lnj"], has_halo)
        c_m[:, k] = fresh * f_gal
        direct = p["f_deliv"] * c_m[:, k]
        c_m[:, k] -= direct
        c_F_up[:, k] = f_gal
        H["gas_un"][:, j] = H["gas_un"][:, k] + fresh * (1.0 - f_gal)

        # ---- 3. transfer to the nucleus ---------------------------------------------------------------------------------
        # Galaxy gas whose j is now below the nuclear threshold moves to the nucleus, each cohort keeping its history.
        ln_j_nuc = amom.ln_j_threshold(M_dm_nuc + bh0 + gn0 + sn0, R_nuc, has_halo)
        moved = amom.nuclear_transfer(c_m, c_ln_jmed, c_F_up, c_F_cur, c_cut, ln_j_nuc, p["sigma_lnj"], k + 1) + direct
        H["transfer_nuc"][:, j] = moved
        gas_nuc = gn0 + moved
        gas_gal = c_m[:, :k + 1].sum(axis=1)
        gas_bh, stars_nuc, stars_gal = bh0, sn0, sg0

        # ---- 4. consumption and feedback --------------------------------------------------------------------------------
        # Per sub-step: (a) free-fall times from the mass enclosed in the nuclear and galaxy radii; (b) what the black hole and
        # the star formation would take; (c) a reservoir that cannot meet its demands reduces all of them by the same factor;
        # (d) winds, driven by what was formed and accreted, take gas from both reservoirs in proportion to their mass.
        dts = dt / n_sub
        tot = {name: np.zeros(N) for name in ("bh_growth", "sf_nuc", "sf_gal", "wind_demand", "wind_agn", "wind_sn",
                                              "wind_taken", "wind_lost", "supply")}
        lim_nuc, lim_gal, capped_any = (np.zeros(N, dtype=bool) for _ in range(3))
        t_ff_start = None
        for _ in range(n_sub):
            # a. free-fall times
            t_ff_nuc = free_fall_time(M_dm_nuc + gas_bh + gas_nuc + stars_nuc, R_nuc)
            t_ff_gal = free_fall_time(M_dm_gal + gas_bh + gas_gal + gas_nuc + stars_nuc + stars_gal, R_gal)
            if t_ff_start is None:
                t_ff_start = (t_ff_nuc, t_ff_gal)

            # b. demands
            if p["feeding"] == "eta":
                supply = bh_proc.free_fall_supply(gas_nuc, inverse_free_fall_time(t_ff_nuc), p["eta_acc"])
            else:
                supply = bh_proc.torque_supply_rate(gas_nuc, stars_nuc, gas_bh, R_nuc, p["eps_T"], p["torque_f_d"], epsilon)
            if can_cool is not None:
                supply = supply * can_cool
            tot["supply"] += supply / n_sub
            bh_demand = bh_proc.strict_eddington_step(gas_bh, supply, kappa_edd, dts) - gas_bh
            sf_nuc_demand = star_formation_demand(gas_nuc, t_ff_nuc, p["epsilon_sf"], dts)
            sf_gal_demand = star_formation_demand(gas_gal, t_ff_gal, p["epsilon_sf"], dts)
            if can_cool is not None:
                sf_nuc_demand, sf_gal_demand = sf_nuc_demand * can_cool, sf_gal_demand * can_cool

            # c. each reservoir meets its demands, or all of them in the same proportion
            share_nuc = sharing_factor(bh_demand + sf_nuc_demand, gas_nuc)
            share_gal = sharing_factor(sf_gal_demand, gas_gal)
            lim_nuc |= share_nuc < 1.0
            lim_gal |= share_gal < 1.0
            bh_growth, sf_nuc, sf_gal = bh_demand * share_nuc, sf_nuc_demand * share_nuc, sf_gal_demand * share_gal
            tot["bh_growth"] += bh_growth
            tot["sf_nuc"] += sf_nuc
            tot["sf_gal"] += sf_gal
            new_bh, new_stars_nuc, new_stars_gal = gas_bh + bh_growth, stars_nuc + sf_nuc, stars_gal + sf_gal
            nuc = settle(gas_nuc - bh_growth - sf_nuc, gas_nuc, "nuclear gas")
            gal = settle(gas_gal - sf_gal, gas_gal, "galaxy gas")
            c_m[:, :k + 1] *= np.where(gas_gal > 0, gal / np.where(gas_gal > 0, gas_gal, 1.0), 1.0)[:, None]

            # torque feeding can leave inflow that the hole does not keep: ignore it, lose it or return it to the galaxy
            unretained = bh_proc.unretained_gas(bh_growth, nuc, p["feeding"], p["torque_unretained"], p["torque_retention"])
            nuc = nuc - unretained
            if p["torque_unretained"] == "return":
                gal = gal + unretained
                lost = np.zeros(N)
            else:
                lost = unretained

            # d. winds
            H_wind = utils.hubble_rate_per_s(z_mid) if cosmology is None else cosmology.H_per_s(z_mid)
            wind_agn = feedback.agn_wind_mass(bh_growth / dts, hm, H_wind, dts, epsilon=epsilon,
                                              f_mom=p["f_mom"], mode=p["agn_wind"], eps_w=p["eps_w"])
            eta_sn = supernovae_feedback.mass_loading_factor(z_mid, hm / Msun_g, 0.0)        # takes Msun
            wind_sn = feedback.sn_wind_mass(p["eta_sn_scale"], eta_sn, sf_nuc + sf_gal)
            wind = wind_agn + wind_sn
            take, keep, share, capped = feedback.take_from_gas(wind, gal, nuc)
            capped_any |= capped
            c_m[:, :k + 1] *= keep[:, None]
            tot["wind_demand"] += wind
            tot["wind_agn"] += wind_agn * share
            tot["wind_sn"] += wind_sn * share
            tot["wind_taken"] += take
            tot["wind_lost"] += lost
            gas_gal, gas_nuc, gas_bh = gal * keep, nuc * keep, new_bh
            stars_gal, stars_nuc = new_stars_gal, new_stars_nuc

        # ---- record the state at the end of the step ----------------------------------------------------------------------
        H["t_ff_nuc"][:, j], H["t_ff_gal"][:, j] = t_ff_start
        H["A_bh"][:, j] = tot["supply"]
        limiter_nuc[:, j], limiter_gal[:, j], wind_cap[:, j] = lim_nuc, lim_gal, capped_any
        H["bh"][:, j] = gas_bh
        H["stars_nuc"][:, j], H["stars_gal"][:, j] = stars_nuc, stars_gal
        H["sfr_nuc"][:, j], H["sfr_gal"][:, j] = tot["sf_nuc"] / dt, tot["sf_gal"] / dt
        H["wind_demand"][:, j], H["wind_taken_agn"][:, j], H["wind_taken_sn"][:, j] = tot["wind_demand"], tot["wind_agn"], tot["wind_sn"]
        cum_out += tot["wind_taken"] + tot["wind_lost"]
        H["mdot_out"][:, j] = (tot["wind_taken"] + tot["wind_lost"]) / dt
        H["mdot_out_sn"][:, j] = tot["wind_sn"] / dt
        H["gas_nuc"][:, j], H["gas_gal"][:, j] = gas_nuc, gas_gal
        if p["torque_unretained"] == "return":
            # returned gas joins the newest cohort if the older cohorts cannot hold it
            c_m[:, k] += np.maximum(H["gas_gal"][:, j] - c_m[:, :k + 1].sum(axis=1), 0.0)

    # ---- results, converted back to Msun, Gyr and Msun/Gyr ---------------------------------------------------------------------
    mass = lambda x: x / Msun_g
    rate = lambda x: x * (Gyr_s / Msun_g)
    time = lambda x: x / Gyr_s
    # baryons: what is in the reservoirs plus what was expelled must equal what arrived
    baryon_now = (H["gas_gal"][:, -1] + H["gas_nuc"][:, -1] + H["gas_un"][:, -1] + H["gas_hot"][:, -1] + H["stars_gal"][:, -1]
                  + H["stars_nuc"][:, -1] + (H["bh"][:, -1] - np.where(planted, seed, 0.0)) + cum_out)
    residual = (baryon_now - cum_in) / np.maximum(cum_in, Msun_g)
    resolved = halo_msun > 0
    first = np.argmax(resolved, axis=1)
    formed = resolved.any(axis=1)
    host_baryons = f_b * M
    with np.errstate(divide="ignore", invalid="ignore"):
        bh_to_host = np.where(resolved, H["bh"] / host_baryons, np.nan)
        seed_at_formation = np.where(formed, seed / host_baryons[np.arange(N), first], np.nan)
        budget_ratio = np.where(halo_gain > 0, cum_in / (f_b * halo_gain), np.nan)
    return dict(
        transfer_nuc=mass(H["transfer_nuc"]), bh_to_host_baryons=bh_to_host, seed_over_host_baryons_at_formation=seed_at_formation,
        z_seed_planted=z_planted, z_first_resolved=np.where(formed, z[first], np.nan),
        bh_mass=mass(H["bh"]), gas_gal=mass(H["gas_gal"]), gas_nuc=mass(H["gas_nuc"]), gas_unavailable=mass(H["gas_un"]), gas_hot=mass(H["gas_hot"]), mdot_cool=rate(H["mdot_cool"]),
        stars_gal=mass(H["stars_gal"]), stars_nuc=mass(H["stars_nuc"]),
        gas_mass=mass(H["gas_gal"] + H["gas_nuc"]), stars_mass=mass(H["stars_gal"] + H["stars_nuc"]),
        halo_mass=halo_msun, cosmic_time=t_gyr, redshift=z,
        mdot_in=rate(H["mdot_in"]), mdot_out=rate(H["mdot_out"]), mdot_out_sn=rate(H["mdot_out_sn"]), A_bh=rate(H["A_bh"]),
        sfr_gal=rate(H["sfr_gal"]), sfr_nuc=rate(H["sfr_nuc"]), t_ff_gal=time(H["t_ff_gal"]), t_ff_nuc=time(H["t_ff_nuc"]),
        kappa_edd=kappa_edd * Gyr_s,
        limiter_nuc=limiter_nuc, limiter_gal=limiter_gal, wind_cap=wind_cap, wind_demand=mass(H["wind_demand"]),
        wind_taken_agn=mass(H["wind_taken_agn"]), wind_taken_sn=mass(H["wind_taken_sn"]), baryon_residual=residual,
        cum_in=mass(cum_in), halo_gain=mass(halo_gain), halo_decrease_clipped=mass(halo_clipped), budget_ratio=budget_ratio,
    )


# The run specifications fill in defaults from this dictionary (see paper_drivers.provenance.resolved_kwargs).
run.defaults = PARAMETERS


# ---------------------------------------------------------------------------------------------------------------------
# The critical seed
# ---------------------------------------------------------------------------------------------------------------------
# The smallest black hole seed mass that, by the end of the run, has grown to a fraction f_BH of the stellar mass of its host.
# The target is F(M_seed) = M_BH / (f_BH M_star) - 1 at the last grid node. The root is found by bisection in ln M_seed, with
# ``run`` on every halo at each trial seed. F is assumed to cross zero once; ``single_crossing_report`` tests that on a grid of
# seeds. Both functions take the keywords of ``run`` (``PARAMETERS`` names, and ``halo_growth_rate`` for inflow='rate').

def target_residual(result, f_bh):
    """F = M_BH(final) / (f_BH M_star,tot(final)) - 1, per halo."""
    return result["bh_mass"][:, -1] / (f_bh * result["stars_mass"][:, -1]) - 1.0


def critical_seed(halo_mass, redshift, f_bh=FIDUCIAL.f_bh, seed_mass_lo=1e-2, seed_mass_hi=None, n_iter=40,
                  return_F=False, **model_kwargs):
    """
    M_seed,crit by bisection in ln M_seed on F at the last grid point. The bracket runs from ``seed_mass_lo`` to
    ``seed_mass_hi`` (default 2 f_BH f_b M_halo,final, the seed that would be the whole target alone).
    Returns (M_seed_crit, never_reaches_target, already_above_at_lo), plus F at the solution if ``return_F``.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    lo = np.full(N, float(seed_mass_lo))
    hi = (2.0 * f_bh * FIDUCIAL.f_b * halo_mass[:, -1]) if seed_mass_hi is None else np.full(N, float(seed_mass_hi))

    def F(seed):
        return target_residual(run(halo_mass, redshift, seed, **model_kwargs), f_bh)

    above, never = F(lo) > 0.0, F(hi) < 0.0
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        neg = F(mid) < 0.0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    M = np.where(above | never, np.nan, np.sqrt(lo * hi))
    if return_F:
        return M, never, above, F(np.where(np.isnan(M), lo, M))
    return M, never, above


def single_crossing_report(halo_mass, redshift, f_bh=FIDUCIAL.f_bh, n_grid=33, seed_mass_lo=1e-2, **model_kwargs):
    """
    Test, for every tree, that F(M_seed) crosses zero exactly once, on a log-spaced seed grid between the bisection bracket
    limits. Returns per-tree arrays: n_sign_changes (the quantity that matters for the bisection), max_decrease (largest fall
    of F between adjacent grid seeds; informational: F can fall at seeds far above the root, where the black hole's own
    feedback removes gas, without affecting the root), the seeds and F. A grid cannot exclude a crossing pair narrower than
    its spacing, so use n_grid >= 33 (about 0.9 dex per interval over 1e-2 to 1e12 Msun) and treat the result as a check,
    not a proof.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    hi = 2.0 * f_bh * FIDUCIAL.f_b * halo_mass[:, -1]
    frac = np.linspace(0.0, 1.0, n_grid)
    seeds = np.exp(np.log(seed_mass_lo) + frac[None, :] * (np.log(hi) - np.log(seed_mass_lo))[:, None])
    Fm = np.empty((N, n_grid))
    for i in range(n_grid):
        Fm[:, i] = target_residual(run(halo_mass, redshift, seeds[:, i], **model_kwargs), f_bh)
    sign = np.sign(Fm)
    n_changes = (sign[:, 1:] != sign[:, :-1]).sum(axis=1)
    max_decrease = np.maximum(0.0, (Fm[:, :-1] - Fm[:, 1:])).max(axis=1)
    return dict(n_sign_changes=n_changes, max_decrease=max_decrease, seeds=seeds, F=Fm)
