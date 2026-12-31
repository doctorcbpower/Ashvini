import numpy as np

from .ode import linear_ode_step


def gas_and_stars_step(gas_prev, accretion, B_sf, ML, wind_sfr, feedback_type, bh_accretion, agn_wind, dt, signed=False, return_fraction=0.0):
    """
    One step of the gas reservoir and the stars formed from it:

        dM_gas/dt = A_acc - B_sf*M_gas - eta_w*SFR_wind - dM_BH/dt - AGN wind

    Star formation B_sf*M_gas is always a loss proportional to the gas; for "instantaneous" feedback the
    wind (eta_w*B_sf*M_gas) is as well, otherwise the wind is a given forcing. bh_accretion and agn_wind
    (Msun/Gyr) are given forcing losses. return_fraction R of the gas turned into stars comes straight back (instantaneous recycling): the
    net loss to star formation is B_sf*(1-R)*M_gas, the wind stays proportional to the total rate B_sf*M_gas, and stars_formed is the net.

    Returns (gas_raw, stars_formed, gas_forcing, gas_decay). gas_raw can be slightly negative where the
    decay is fast relative to dt; the caller sets a negative value to zero. Integrating dy/dt = F - D*y gives
    D * integral(y dt) = y0 + F*dt - y1 exactly, so the stars formed are (B_sf / D) * (y0 + F*dt - y1):
    no first-order lag, and gas + stars + removed mass balance to round-off. A reservoir empty at the start
    of the step but filling during it forms stars in that step; where a negative-forcing step would drive
    the raw solution below zero, the stars formed are set to zero (unless ``signed``: the linear diagnostic, where negative gas forms negative stars).
    """
    if feedback_type == "instantaneous":
        gas_forcing = accretion - bh_accretion - agn_wind
        gas_decay = B_sf * (1.0 - return_fraction + ML)
    else:
        gas_forcing = accretion - ML * wind_sfr - bh_accretion - agn_wind
        gas_decay = B_sf * (1.0 - return_fraction)
    gas_raw = linear_ode_step(gas_prev, gas_forcing, gas_decay, dt)
    # no star formation (B_sf = 0 for a halo whose gas is below the critical surface density) forms no stars
    ratio = B_sf * (1.0 - return_fraction) / np.where(gas_decay > 0, gas_decay, 1.0)
    stars_formed = np.where(gas_decay > 0, ratio, 0.0) * (gas_prev + gas_forcing * dt - gas_raw)
    if not signed:
        stars_formed = np.maximum(stars_formed, 0.0)
    return gas_raw, stars_formed, gas_forcing, gas_decay


def gas_runs_out(gas_prev, accretion, B_sf, ML, wind_sfr, feedback_type, bh_accretion, agn_wind, dt, return_fraction=0.0):
    """
    The steps in which the winds would take more gas than there is, which gas_and_stars_step leaves with a negative mass. There the
    reservoir empties at the time t* where the closed-form solution reaches zero; stars form until then, and afterwards what
    arrives leaves with the wind. An instantaneous supernova wind is proportional to the gas and cannot overdraw it.

    Returns (ran_out, stars_formed, fraction): the mask of those steps, the stars formed in them (net of return_fraction) and the
    fraction of the demanded wind (supernova and AGN together) that was removed.
    """
    gas_raw, _, forcing, decay = gas_and_stars_step(gas_prev, accretion, B_sf, ML, wind_sfr, feedback_type, bh_accretion, agn_wind,
                                                    dt, return_fraction=return_fraction)
    ran_out = (gas_raw < 0) & (forcing < 0)
    if not np.any(ran_out):
        return ran_out, 0.0, 1.0
    D = np.where(decay > 0, decay, 1.0)
    F = np.where(forcing < 0, forcing, -1.0)
    gas = np.maximum(gas_prev, 0.0)
    t_out = np.where(decay > 0, np.log1p(-gas * D / F) / D, -gas / F)
    # dM/dt = F - D M integrated to t_out, where M = 0: D * integral(M dt) = M0 + F t_out
    stars = np.where(decay > 0, B_sf * (1.0 - return_fraction) / D * (gas + F * t_out), 0.0)
    stars = np.where(ran_out, np.maximum(stars, 0.0), 0.0)
    wanted = (agn_wind + (0.0 if feedback_type == "instantaneous" else ML * wind_sfr)) * dt
    removed = gas + (accretion - bh_accretion) * dt - stars
    fraction = np.where(ran_out & (wanted > 0), np.clip(removed / np.where(wanted > 0, wanted, 1.0), 0.0, 1.0), 1.0)
    return ran_out, stars, fraction
