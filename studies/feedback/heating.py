"""
reservoir.py with the reservoir heated by earlier outflows.

    python -m studies.feedback.heating

The supernova energy of every star-forming step is added to the reservoir (none of it radiated on the way: an upper bound),
and is lost with the gas if a bubble leaves the halo. Heat holds back arriving gas, one unit of mass for each 0.75 V_vir^2 =
3 k T_vir / (2 mu m_p) of energy, and is used up doing so. Two assumptions about the heat not yet used:

    "kept"      it stays until it is used (the most heating can do)
    "radiated"  it also fades on the cooling time of the reservoir gas at the virial temperature

No free parameter. Inflow is on max(t_cool, t_ff). Writes OUT/shell_heating.npz and .png.
"""
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini.constants import Gyr_s, Msun_g, Z_SUN
from ashvini.processes.cooling import hot_gas_cooling_time

from . import reservoir as base
from .common import OUT, moster
from .coupled import slope
from .shell import E_SN

HEATS = ("kept", "radiated")
LAWS = ("default", "molecular")


class Heated(base.Reservoir):
    fades = False

    def __init__(self, n_halos, rate, Z_infall):
        super().__init__(n_halos, rate, Z_infall)
        self.heat = np.zeros(n_halos)       # erg

    def hold(self, arrived, ok, M_h, V, f):
        if self.fades:
            safe = np.where(ok, self.gas, 1.0)
            Z = (self.Z_infall + np.where(ok, self.metals / safe, 0.0)) / Z_SUN
            R = base.virial_radius_velocity(M_h, f.z, base.PLANCK18)[0]
            t = hot_gas_cooling_time(safe * Msun_g, R, V, Z_rel=Z)
            self.heat *= np.exp(-f.dt * Gyr_s / t)
        per_msun = 0.75 * V**2 * Msun_g
        held = np.minimum(arrived, self.heat / per_msun)
        self.heat -= held * per_msun
        return arrived - held


class Fading(Heated):
    fades = True


class HeatingBubble(base.Bubble):
    def __call__(self, f):
        formed = np.broadcast_to(f.stars_formed, f.gas_new.shape) / (1.0 - self.cfg.sf.return_fraction)
        self.reservoir.heat += np.maximum(formed, 0.0) * self.nu_SN * E_SN
        before = self.ejections
        had_gas = self.reservoir.gas + f.gas_new > 0
        super().__call__(f)
        if self.ejections > before:     # an ejection empties both, and the heat goes with them
            self.reservoir.heat = np.where(had_gas & (self.reservoir.gas + f.gas_new <= 0), 0.0, self.reservoir.heat)


def run(job):
    law, heat = job
    out = base.run((law, "cooling", True), Heated if heat == "kept" else Fading, HeatingBubble)
    print(f"  (heat {heat})", flush=True)
    return out


def main():
    jobs = [(law, heat) for law in LAWS for heat in HEATS]
    with Pool(len(jobs)) as pool:
        results = dict(zip(jobs, pool.map(run, jobs, chunksize=1)))
    first = results[jobs[0]]
    hm, z, m0 = first["hm"], first["z"], first["m0"]
    masses = np.unique(m0)
    unheated = np.load(OUT / "shell_reservoir.npz")
    saved = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex="col", sharey="col")
    for col, z_s in enumerate((0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda x: np.array([np.median(x[m0 == m]) for m in masses])
        target = moster(M, z_s)
        print(f"\nz = {z_s}:  slope {lo:.1f}-{hi:.1f}   slope all   log M*/M_h")
        print(f"  {'Moster et al. (2018)':30s} {slope(M, target, lo, hi):6.2f} {slope(M, target, 0, 20):6.2f}  {np.round(np.log10(target / M), 2)}")
        for row, law in enumerate(LAWS):
            ax = axes[row, col]
            ax.loglog(M, target, "k", lw=2, label="Moster et al. (2018)")
            ax.set_title(f"{law} law, z = {z_s:g}", fontsize=10)
            rows = [("no heating", unheated[f"stars_z{z_s:g}_{base.label((law, 'cooling', True))}"], None)]
            rows += [(f"heat {h}", results[law, h]["stars"][:, j], results[law, h]) for h in HEATS]
            for (name, stars, r), colour in zip(rows, ("C0", "C3", "C2")):
                saved[f"stars_z{z_s:g}_{law}_{name}"] = stars
                m = median(stars)
                extra = "" if r is None else (f"   gas in disc/M* {np.round(median(r['gas'][:, j]) / m, 1)}"
                                              f"   reservoir/M_h {np.round(median(r['held'][:, j]) / M, 3)}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    print(f"  {law + ', ' + name:30s} {slope(M, m, lo, hi):6.2f} {slope(M, m, 0, 20):6.2f}  {np.round(np.log10(m / M), 2)}{extra}")
                    ax.loglog(M, m, color=colour, marker=".", label=name)
    for row in (0, 1):
        axes[row, 0].set_ylabel(r"M$_*$ [M$_\odot$]")
    for ax in axes[1]:
        ax.set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_heating.png", dpi=150)
    np.savez(OUT / "shell_heating.npz", **saved)
    print(f"\nsaved {OUT / 'shell_heating.png'}")


if __name__ == "__main__":
    main()
