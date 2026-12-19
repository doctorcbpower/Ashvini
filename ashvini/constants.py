"""
Canonical physical and astronomical constants (CGS unless noted), shared
across every growth-model implementation in this package.

Single source of truth: black_holes_growth.py and
black_holes_growth_slimdisk.py previously each hard-coded their own
independent copy of these values. They happened to agree, but nothing
enforced that -- exactly the failure mode that produced a real (if small)
numerical mismatch when this session's paper-analysis prototype (a
separate, standalone reimplementation -- see
docs/2026_paper_session_code_catalogue.md -- frozen for reproducibility in
AshviniPapers/.../analysis/prototype_package/) was cross-checked against
this package: the prototype used its own independently-rounded constants
(m_p=1.673e-24 g, c=2.998e10 cm/s, sigma_T=6.652e-25 cm^2, 1 Gyr=3.156e16 s)
that differ from the values below at the third significant figure. That
mismatch was ~0.02-0.3% -- three orders of magnitude below any effect the
paper actually reports, so it does not change any conclusion -- but it is
exactly the kind of silent drift a shared module prevents from recurring
*within* this package going forward.

Values are CODATA 2018 (G, m_p, sigma_T, k_B, c) and IAU (the parsec, the solar mass from the nominal GM_sun with
the CODATA G, and the Julian year in the Gyr). Before December 2026 G, c, m_p, sigma_T and the solar mass were rounded
values (6.674e-8, 3.0e10, 1.67e-24, 6.65e-25, 1.98892e33), and a few modules carried constants of their own. Everything
now imports from here, so there is one value of each constant in the package. Changing a value here changes results.
"""

G = 6.67430e-8             # gravitational constant, cm^3 g^-1 s^-2 (CODATA 2018)
c = 2.99792458e10          # speed of light, cm/s (exact)
m_p = 1.67262192369e-24    # proton mass, g (CODATA 2018)
m_H = 1.673532838e-24      # hydrogen atom mass, g (1.00782503223 u, CODATA 2018 u)
sigma_thomson = 6.6524587321e-25  # Thomson cross section, cm^2 (CODATA 2018)
k_B = 1.380649e-16         # Boltzmann constant, erg/K (exact)

Gyr_s = 3.15576e16              # seconds per Gyr (Julian year, IAU)
Msun_g = 1.98841e33             # grams per solar mass (IAU 2015 nominal GM_sun / CODATA 2018 G)
pc_cm = 3.0856775814913673e18   # cm per parsec (IAU 2015, exact)
kpc_cm = 1.0e3 * pc_cm          # cm per kiloparsec
Mpc_cm = 1.0e6 * pc_cm          # cm per megaparsec
yr_s = Gyr_s / 1.0e9            # seconds per Julian year

# Solar metallicity as a mass fraction. Every metallicity in run_params.yaml carries its unit in its
# name (..._Zsun); the code works in absolute mass fractions and converts once, here.
Z_SUN = 0.015

# Constants of the model rather than of physics. They are here for the same reason: one value, imported everywhere it is used.
FREEFALL_IN_HUBBLE_TIMES = 0.141   # the free-fall time of star formation and black hole growth, t_ff = 0.141 t_Hubble(z) (Menon et al 2024, Eq. 2)
MU_NEUTRAL = 1.22                  # mean molecular weight of neutral primordial gas (virial temperature, cooling threshold)
