"""
How much gas the supernovae remove, per unit mass of stars formed (the mass loading eta_w), as a function of
redshift, halo mass and stellar metallicity. Three wind models; each has `mass_loading(z, halo_mass,
stellar_metallicity)` returning eta_w (shape of halo_mass). Choose with `supernova.wind_model`.

  ashvini    eta_w = epsilon_p * pi_fid * (1e11.5/M_h)^(1/3) * (9/(1+z))^(1/2) * f(Z_star): the calibrated
             prescription of Menon et al. It follows V_esc^-1, which is a momentum-conserving wind
             (it equals the momentum-driven wind below with f_p = 0.7625 to 0.2 percent for 1e6-1e10 Msun,
             z = 5-15, p_SN = 3e5 Msun km/s, 8-100 Msun progenitors).
  stellar_mass  eta_w = min(eta_max, max(0, eta_norm (M_star/1e10)^(-eta_p) - eta_c)): the Kravtsov & Manwadkar (2022)
             loading, a function of the stellar mass at the start of the step (grid integrator only)
  momentum   each supernova removes f_p * p_SN / v_esc;       eta_w = nu_SN * f_p * p_SN / v_esc
  energy     each supernova removes 2 eps_fb E_SN / v_esc^2;  eta_w = nu_SN * 2 eps_fb E_SN / v_esc^2

nu_SN is the number of supernova progenitors per Msun of stars formed (imf.nu_SN for the configured IMF and
progenitor range). The momentum and energy wind models give the mass an average supernova would remove if the
reservoir held enough gas; the limit at the gas actually present is applied by the time integrator that has it
(per event in the event integrator; not at all in the grid integrator, which sets a negative gas mass to zero afterwards).
"""
import numpy as np

from ..processes import halo
from ..config import resolve
from ..constants import Msun_g
from ..processes.feedback import metallicity_function, supernova_mass_loading
from ..processes.imf import sn_per_msun


def mass_loading_factor(redshift, halo_mass, stellar_metallicity, cfg=None):
    """processes.feedback.supernova_mass_loading (the 'ashvini' wind model) with the parameters of cfg.sn."""
    s = resolve(cfg).sn
    return supernova_mass_loading(redshift, halo_mass, stellar_metallicity, epsilon_p=s.epsilon_p, pi_fid=s.pi_fid,
                                  mass_slope=s.mass_slope, redshift_slope=s.redshift_slope, metallicity_step=s.metallicity_step)


class AshviniLoading:
    def __init__(self, cfg):
        self.cfg = cfg
        self.nu_SN = sn_per_msun(cfg.sn)

    def per_supernova(self, redshift, halo_mass, stellar_metallicity):
        """Msun removed by one supernova, for the event integrator: the mass loading divided by nu_SN."""
        return self.mass_loading(redshift, halo_mass, stellar_metallicity) / self.nu_SN

    def mass_loading(self, redshift, halo_mass, stellar_metallicity, stellar_mass=None):
        return mass_loading_factor(redshift, halo_mass, stellar_metallicity, self.cfg)


class StellarMassLoading:
    """Loading set by the stellar mass: zero above M_star = 1e10 (eta_norm / eta_c)^(1/eta_p) Msun, at most eta_max."""
    def __init__(self, cfg):
        self.cfg = cfg

    def mass_loading(self, redshift, halo_mass, stellar_metallicity=None, stellar_mass=None):
        if stellar_mass is None:
            raise ValueError("The stellar_mass wind model needs the stellar mass (grid integrator only).")
        sn_ = self.cfg.sn
        x = np.maximum(np.asarray(stellar_mass, dtype=float), 1.0e-30) / 1.0e10
        eta = np.minimum(sn_.eta_max, np.maximum(0.0, sn_.eta_norm * x ** (-sn_.eta_p) - sn_.eta_c))
        return np.where(np.asarray(halo_mass, dtype=float) > 0, eta, 0.0)


class _SupernovaWind:
    def __init__(self, cfg):
        self.cfg = cfg
        self.nu_SN = sn_per_msun(cfg.sn)

    def mass_per_supernova(self, redshift, halo_mass):
        """Msun removed by one supernova (before the limit at the gas present); 0 for an empty halo."""
        halo_mass = np.asarray(halo_mass, dtype=float)
        resolved = halo_mass > 0
        v_esc = halo.v_esc_cms(np.where(resolved, halo_mass, 1.0), redshift)
        return np.where(resolved, self._per_supernova(v_esc), 0.0)

    def mass_loading(self, redshift, halo_mass, stellar_metallicity=None, stellar_mass=None):
        return self.nu_SN * self.mass_per_supernova(redshift, halo_mass)

    def per_supernova(self, redshift, halo_mass, stellar_metallicity=None):
        return self.mass_per_supernova(redshift, halo_mass)


class MomentumDrivenWind(_SupernovaWind):
    def _per_supernova(self, v_esc):
        sn_ = self.cfg.sn
        return sn_.f_p * sn_.p_SN_msun_kms / (v_esc / 1.0e5)


class EnergyDrivenWind(_SupernovaWind):
    def _per_supernova(self, v_esc, eps_fb=None):
        sn_ = self.cfg.sn
        return 2.0 * (sn_.eps_fb if eps_fb is None else eps_fb) * sn_.E_SN_erg / v_esc ** 2 / Msun_g

    def per_supernova(self, redshift, halo_mass, stellar_metallicity=None, eps_fb=None):
        """As the other wind models, with the coupling eps_fb optionally given for this call (event integrator's coupling_change_mass)."""
        halo_mass = np.asarray(halo_mass, dtype=float)
        resolved = halo_mass > 0
        v_esc = halo.v_esc_cms(np.where(resolved, halo_mass, 1.0), redshift)
        return np.where(resolved, self._per_supernova(v_esc, eps_fb), 0.0)


def make_wind_model(cfg):
    """The wind model selected by cfg.sn.wind_model."""
    return {"ashvini": AshviniLoading, "momentum": MomentumDrivenWind, "energy": EnergyDrivenWind,
            "stellar_mass": StellarMassLoading}[cfg.sn.wind_model](cfg)
