"""
The mass loading the persistent bubble of accumulate.py delivers, what Moster et al. would require, and what the supernova
energy allows.

    python -m studies.feedback.loading

All three are cumulative to redshift z, per unit mass of stars formed:

    delivered   gas ejected / stars formed, in the run with the bubble (internal pressure, free-fall star formation)
    required    (gas accreted - M*_Moster) / M*_Moster: the loading that would leave Moster's stellar mass if every accreted
                baryon that is not a star had been removed
    allowed     e <1/V_vir^2>, e the supernova energy per unit stellar mass and the mean weighted by the run's star
                formation: all of the energy spent lifting gas from the halo, e M* = M_ejected V_vir^2

Writes OUT/shell_loading.npz and .png.
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.constants import Msun_g
from ashvini.cosmology import PLANCK18
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.halo_structure import virial_radius_velocity
from ashvini.processes.imf import sn_per_msun

from .accumulate import AccumulatingShell
from .common import OUT, moster
from .coupled import N_EACH, NoWind
from .shell import E_SN

REDSHIFTS = (0.1, 2.0, 4.0)


class Tally(AccumulatingShell):
    """The bubble, with running totals of gas accreted, gas ejected, stars formed and stars formed / V_vir^2 at every step."""

    def __init__(self, nu_SN, n_halos, n_steps):
        super().__init__(nu_SN, n_halos, pressure=True)
        self.accreted, self.ejected, self.stars, self.stars_over_V2 = (np.zeros((n_halos, n_steps)) for _ in range(4))

    def __call__(self, f):
        before = f.gas_new.copy()
        super().__call__(f)
        j, ok = f.j, f.halo_mass > 0
        formed = np.broadcast_to(f.stars_formed, ok.shape)
        V = virial_radius_velocity(np.where(ok, f.halo_mass, 1.0) * Msun_g, f.z, PLANCK18)[1]
        for total, step in ((self.accreted, f.supply_rate * f.dt), (self.ejected, before - f.gas_new), (self.stars, formed),
                            (self.stars_over_V2, np.where(ok, formed / V ** 2, 0.0))):
            total[:, j] = total[:, j - 1] + step


class Start(Process):
    name = "tally_supply"

    def __init__(self):
        self.supply_rate = None

    def __call__(self, f):
        self.supply_rate = f.supply_rate


def main():
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z, m0 = d["hm"][pick], d["z"], d["m0"][pick]
    t = utils.time_at_z(z)
    nu_SN = sn_per_msun(cfg.sn)
    tally = Tally(nu_SN, len(hm), len(z))
    tally.cosmic_time = t
    integrator = GridIntegrator(cfg)
    integrator.edit_chain = lambda chain: chain.replace("feedback", NoWind()).insert_after("floors", tally)
    integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)

    e = nu_SN * E_SN / Msun_g          # erg per g of stars = (cm/s)^2
    masses = np.unique(m0)
    saved = {"m0": m0}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for axis, z_s in zip(axes, REDSHIFTS):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        target = moster(M, z_s)
        with np.errstate(divide="ignore", invalid="ignore"):
            delivered = tally.ejected[:, j] / tally.stars[:, j]
            allowed = e * tally.stars_over_V2[:, j] / tally.stars[:, j]
        accreted = tally.accreted[:, j]
        median = lambda x: np.array([np.nanmedian(x[m0 == m]) for m in masses])
        acc, got, cap = median(accreted), median(delivered), median(allowed)
        need = np.maximum(acc / target - 1.0, 0.0)
        print(f"\nz = {z_s}\n  log M_h    accreted/M_h   delivered   required   allowed   delivered/allowed   required/allowed")
        for k in range(len(masses)):
            print(f"  {np.log10(M[k]):6.2f}    {acc[k] / M[k]:10.3f}   {got[k]:9.1f}  {need[k]:9.1f}  {cap[k]:8.1f}"
                  f"   {got[k] / cap[k]:12.2f}   {need[k] / cap[k]:16.2f}")
        for name, value in (("delivered", got), ("required", need), ("allowed", cap), ("M_h", M)):
            saved[f"{name}_z{z_s:g}"] = value
        for value, label, colour in ((got, "delivered by the bubble", "C3"), (need, "required by Moster et al.", "k"),
                                     (cap, "allowed by supernova energy", "C0")):
            axis.loglog(M, np.where(value > 0, value, np.nan), color=colour, marker=".", label=label)
        axis.set_title(f"z = {z_s:g}")
        axis.set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[0].set_ylabel("mass removed per unit stellar mass")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "shell_loading.png", dpi=150)
    np.savez(OUT / "shell_loading.npz", **saved)
    print(f"\nsaved {OUT / 'shell_loading.png'}")


if __name__ == "__main__":
    main()
