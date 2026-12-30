"""
V-band absolute magnitudes of model galaxies from their star formation histories, with FSPS single stellar populations
(Conroy, Gunn & White 2009; python-fsps, with the data directory in $SPS_HOME). FSPS is needed only to build the table.

    table = ssp_table()                                  luminosity of 1 Msun formed against age and metallicity
    M_V = v_magnitude(table, t, stars, metals, R)        from the model's stellar mass and stellar metal mass against time

The mass formed in each output interval is the increase in stellar mass over 1 - R (R: the model's return fraction), with the
metallicity of the added stars, spread evenly over the interval. No dust and no nebular emission.
"""
import numpy as np

LOGZSOL = np.array([-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.25])


def ssp_table(imf_type=1, logzsol=LOGZSOL):
    """V-band (Vega) luminosity, in units of 10**(-0.4 M_V), of 1 Msun formed. imf_type 1: Chabrier."""
    import fsps

    sp = fsps.StellarPopulation(zcontinuous=1, sfh=0, imf_type=imf_type, compute_vega_mags=True)
    lum = []
    for z in logzsol:
        sp.params["logzsol"] = float(z)
        lum.append(10.0 ** (-0.4 * sp.get_mags(tage=0.0, bands=["v"])[:, 0]))
    return {"log_age_yr": np.array(sp.log_age), "logzsol": np.array(logzsol, dtype=float), "lum": np.array(lum),
            "z_sun": float(sp.solar_metallicity)}


def v_magnitude(table, t_gyr, stars_mass, stars_metals, return_fraction, n_sub=20):
    """M_V at t_gyr[-1] of each galaxy. stars_mass and stars_metals: (n, n_time), Msun. NaN for a galaxy without stars."""
    t = np.asarray(t_gyr, dtype=float)
    d_m = np.clip(np.diff(stars_mass, axis=1, prepend=0.0), 0.0, None)
    d_z = np.clip(np.diff(stars_metals, axis=1, prepend=0.0), 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        lz = np.log10(np.where(d_m > 0, d_z / d_m, 0.0) / table["z_sun"])
    lz = np.clip(lz, table["logzsol"][0], table["logzsol"][-1])
    start = np.concatenate([[t[0]], t[:-1]])
    sub = start[:, None] + (t - start)[:, None] * ((np.arange(n_sub) + 0.5) / n_sub)        # (n_time, n_sub)
    log_age = np.log10(np.maximum(t[-1] - sub, 1e-4) * 1.0e9)
    # mean luminosity of each interval's stars, at each tabulated metallicity
    by_z = np.array([np.interp(log_age, table["log_age_yr"], row).mean(axis=1) for row in table["lum"]])
    j = np.clip(np.searchsorted(table["logzsol"], lz, side="right") - 1, 0, len(table["logzsol"]) - 2)
    w = (lz - table["logzsol"][j]) / (table["logzsol"][j + 1] - table["logzsol"][j])
    k = np.arange(len(t))[None, :]
    lum = (1.0 - w) * by_z[j, k] + w * by_z[j + 1, k]
    total = np.sum(d_m / (1.0 - return_fraction) * lum, axis=1)
    with np.errstate(divide="ignore"):
        return np.where(total > 0, -2.5 * np.log10(total), np.nan)
