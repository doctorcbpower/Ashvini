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
