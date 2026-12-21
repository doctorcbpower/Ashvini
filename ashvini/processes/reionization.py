"""
UV-background suppression of gas accretion (Okamoto, Gnedin & Frenk 2008). Pure functions of explicit arguments, so it can be
reused outside Ashvini (Stochastic_Occupation is a consumer) without any of Ashvini's configuration.

Two models. The equilibrium one: the characteristic mass `M_c(z)`, the mass ratio `mu_c`, the shape function `s` and the
suppression of a halo of given mass and redshift (`uv_suppression_equilibrium`), a function of mass and redshift only. And
Ashvini's rate-dependent correction on top of it (`X`, `epsilon`, `uv_suppression_rate_dependent`, which also needs the growth rate
and H(z)): a different, non-equilibrium model, not a different implementation of the same one. Its own audit
(docs/UV_SUPPRESSION_AUDIT.md) found it behaves problematically at low mass.

Every function here takes its physical parameters explicitly (`z_rei`, `gamma`, `omega`) -- none of
them are read from a global, a config object, or any Ashvini-specific state. `m_halo` is physical
Msun throughout (not Msun/h) -- Ashvini's own callers already convert from the tree's Msun/h before
calling into this module (see `ashvini/trees/pymctrees_adapter.py`).

Mathematical definitions are copied verbatim from the pre-extraction `ashvini/components/reionization.py`
(module-level `beta`/`c_omega` derivation, and the bodies of `M_c`, `mu_c`, `s`); see
`tests/test_reionization.py` for the regression values and `tests/test_reionization_physics.py` for direct tests of this module.
"""
import numpy as np


def beta(z_rei, gamma):
    """
    Derived shape parameter fixing M_c(z_rei) to the correct value implied by the reionisation
    redshift z_rei (Okamoto, Gnedin & Frenk 2008). Depends only on (z_rei, gamma).
    """
    return z_rei * (np.log(1.82 * (10 ** 3) * np.exp(-0.63 * z_rei) - 1) ** (-1 / gamma))


def c_omega(omega):
    """
    Derived normalisation constant used by the suppression shape function s(x, omega). Depends
    only on omega. (Previously duplicated inline inside s(x, y)'s own formula and, separately, as
    a module-level global in ashvini.components.reionization and ashvini.configure -- s() below now calls
    this directly instead of re-deriving the same sub-expression.)
    """
    return 2 ** (omega / 3) - 1


def M_c(z, z_rei, gamma):
    """
    Characteristic mass scale for reionisation (Okamoto, Gnedin & Frenk 2008), physical Msun --
    not Msun/h. The mass at which the baryon fraction is suppressed by a factor of two compared to
    the universal value, because of the UV background.
    """
    b = beta(z_rei, gamma)
    return 1.69 * (10 ** 10) * (np.exp(-0.63 * z) / (1 + np.exp((z / b) ** gamma)))


def mu_c(z, m_halo, z_rei, gamma):
    """m_halo / M_c(z, z_rei, gamma). m_halo: physical Msun."""
    return m_halo / M_c(z, z_rei, gamma)


def s(x, omega):
    """
    Suppression shape function (Okamoto, Gnedin & Frenk 2008): s(mu_c, omega) is the equilibrium
    fraction of the universal baryon accretion rate a halo retains. s(1, omega) = 0.5 exactly, for
    any omega (the definition of M_c: baryon fraction suppressed by a factor of two at m_halo=M_c).
    """
    c = c_omega(omega)
    return (1 + c * (x ** (-omega))) ** (-3 / omega)


def uv_suppression_equilibrium(z, m_halo, z_rei, gamma, omega):
    """
    Fraction of the cosmological baryon accretion a halo of mass m_halo (physical Msun) keeps at redshift z: the equilibrium
    suppression s(M / M_c(z), omega), a function of mass and redshift only (1 above z = 10, 0 for a halo with no mass). It does
    not depend on the growth rate, so it does not depend on the time step of the trees. Rate-dependent form: ashvini.components.reionization.
    """
    z = np.asarray(z, dtype=float)
    m_halo = np.asarray(m_halo, dtype=float)
    suppression = np.ones_like(z)
    mask = z <= 10
    mh = m_halo[mask]
    resolved = mh > 0
    values = s(mu_c(z[mask], np.where(resolved, mh, 1.0), z_rei, gamma), omega)
    suppression[mask] = np.where(resolved, values, 0.0)
    return suppression


def X(z, m_halo, z_rei, gamma, omega):
    """X = 3 c M^omega / (1 + c M^omega), with M = M_c(z) / m_halo and c = c_omega(omega): the factor of the rate-dependent form."""
    c_om = c_omega(omega)
    M_omega = (M_c(z, z_rei, gamma) / m_halo) ** (omega)
    return (3 * c_om * M_omega) / (1 + c_om * M_omega)


def epsilon(z, z_rei, gamma):
    """
    epsilon(z) = 0.63 / (1 + exp(u)) + gamma z^(gamma-1) / beta^gamma exp(u) / (1 + exp(u))^2, u = (z / beta)^gamma: the log
    derivative of M_c with redshift, up to a sign, in the rate-dependent form. u is huge well inside the z <= 10 mask (about 640
    at z = 10 for z_rei = 7, gamma = 15), so exp(u) / (1 + exp(u))^2 is written exp(-u) / (1 + exp(-u))^2, the same function, which
    is 0 and not inf/inf = nan when exp(u) overflows.
    """
    b = beta(z_rei, gamma)
    with np.errstate(over="ignore"):
        u = (z / b) ** gamma
        part2 = (gamma * (z ** (gamma - 1)) / (b ** gamma)) * np.exp(-u) / (1 + np.exp(-u)) ** 2
        return (0.63) / (1 + np.exp(u)) + part2


def uv_suppression_rate_dependent(z, m_halo, mdot_halo, hubble, z_rei, gamma, omega):
    """
    Fraction of the cosmological baryon accretion a halo keeps, including a correction for how fast the halo grows: the
    equilibrium s(mu_c, omega) times [(1 + X) - 2 epsilon M X (1 + z) H(z) / Mdot_halo], at least 0. This is a different,
    non-equilibrium model, not a different implementation of the equilibrium one; its own audit found it behaves badly at low mass.

    ``hubble`` is a function of redshift returning H(z) in the units in which ``mdot_halo / m_halo`` is a rate; ashvini's wrapper
    passes the package cosmology's H(z) in km/s/Mpc against halo growth in Msun/Gyr, which looks like a unit mismatch (see components/reionization.py).
    Equal to 1 above z = 10 and 0 for a halo with no mass or no growth.
    """
    z = np.asarray(z)
    m_halo = np.asarray(m_halo)
    mdot_halo = np.asarray(mdot_halo)
    suppression = np.ones_like(z)
    mask = z <= 10
    z_masked, mh_masked, mdot_masked = z[mask], m_halo[mask], mdot_halo[mask]
    # a halo with no mass or no growth (a not-yet-formed progenitor) has no accretion to suppress: 0, guarded here so that
    # m_halo = 0 (a divide by zero in mu_c, X and s) does not give inf or nan
    resolved = (mh_masked > 0) & (mdot_masked > 0)
    mh_safe = np.where(resolved, mh_masked, 1.0)
    mdot_safe = np.where(resolved, mdot_masked, 1.0)
    mu_vals = mu_c(z_masked, mh_safe, z_rei, gamma)
    x_vals = X(z_masked, mh_safe, z_rei, gamma, omega)
    eps_vals = epsilon(z_masked, z_rei, gamma)
    ratio_term = 2 * eps_vals * mh_safe * x_vals * (1 + z_masked) * hubble(z_masked) / mdot_safe
    suppressed = s(mu_vals, omega) * ((1 + x_vals) - ratio_term)
    suppression[mask] = np.maximum(np.where(resolved, suppressed, 0.0), 0.0)
    return suppression
