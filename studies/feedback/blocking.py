"""
accumulate.py (one bubble with internal pressure) in which the bubble also stops new gas from falling in.

    python -m studies.feedback.blocking        (after studies.feedback.accumulate, whose results it compares against)

Two rules that bracket the effect. The gas turned away never arrives.

    outside   no infall while the last ejected shell is outside the halo's current R_vir. After ejection it coasts under
              gravity, R^2 = R_e^2 + 2 R_e v_e tau - 2 sigma^2 tau^2, with R_e, v_e and sigma those at ejection
    any       the same, and also no infall while a bubble inside the halo is expanding, however small it is

Writes OUT/shell_blocking.npz and .png.
"""
import warnings
from multiprocessing import Pool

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

from .accumulate import GYR, AccumulatingShell
from .common import OUT, moster
from .coupled import N_EACH, NoWind, slope

RULES = ("outside", "any")


class BlockingShell(AccumulatingShell):
    def __init__(self, nu_SN, n_halos, rule):
        super().__init__(nu_SN, n_halos, pressure=True)
        self.rule = rule
        self.shells = [None] * n_halos          # (step of ejection, R_e, v_e, sigma)
        self.blocked = np.zeros(n_halos, dtype=bool)
        self.blocked_time, self.total_time = np.zeros(n_halos), 0.0

    def on_eject(self, i, j, shell, bubble):
        R, p = bubble[0], bubble[1]
        self.shells[i] = (j, R, p / (shell.A * R), shell.sigma)

    def __call__(self, f):
        super().__call__(f)
        t = self.cosmic_time[f.j]
        for i, last in enumerate(self.shells):
            blocked = False
            if last is not None and f.halo_mass[i] > 0:
                j, R, v, sigma = last
                tau = (t - self.cosmic_time[j]) * GYR
                R2 = R ** 2 + 2 * R * v * tau - 2 * sigma ** 2 * tau ** 2
                R_vir = float(virial_radius_velocity(f.halo_mass[i] * Msun_g, f.z, PLANCK18)[0])
                blocked = R2 > R_vir ** 2 or tau == 0
                if not blocked:
                    self.shells[i] = None
            if self.rule == "any" and self.bubbles[i] is not None and self.bubbles[i][1] > 0:
                blocked = True
            self.blocked[i] = blocked


class Block(Process):
    """Goes after "supply": the state of the shell at the end of the last step decides whether gas arrives in this one."""
    name = "block_infall"

    def __init__(self, shell):
        self.shell = shell

    def __call__(self, f):
        dt = self.shell.cosmic_time[f.j] - self.shell.cosmic_time[f.j - 1]
        self.shell.blocked_time += np.where(self.shell.blocked, dt, 0.0)
        self.shell.total_time += dt
        f.supply_rate = np.where(self.shell.blocked, 0.0, f.supply_rate)


def run(rule):
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z = d["hm"][pick], d["z"]
    t = utils.time_at_z(z)
    shell = BlockingShell(sn_per_msun(cfg.sn), len(hm), rule)
    shell.cosmic_time = t
    integrator = GridIntegrator(cfg)
    integrator.edit_chain = lambda chain: (chain.replace("feedback", NoWind()).insert_after("floors", shell)
                                           .insert_after("supply", Block(shell)))
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    print(f"done: {rule}; {len(shell.ejections)} ejections", flush=True)
    return {"m0": d["m0"][pick], "hm": hm, "z": z, "stars": state.stars_mass, "blocked": shell.blocked_time / shell.total_time}


def main():
    with Pool(len(RULES)) as pool:
        results = pool.map(run, RULES, chunksize=1)
    coupled, one = np.load(OUT / "shell_coupled.npz"), np.load(OUT / "shell_accumulate.npz")
    hm, z, m0 = results[0]["hm"], results[0]["z"], results[0]["m0"]
    masses = np.unique(m0)
    saved = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda stars: np.array([np.median(stars[m0 == m]) for m in masses])
        lines = [("Moster et al. (2018)", moster(M, z_s), "k", "-")]
        lines += [(n, median(source[f"stars_z{z_s:g}_{n}"]), c, "--") for source, n, c in
                  ((coupled, "model's own feedback", "C0"), (coupled, "no stellar feedback", "0.5"), (one, "one bubble, pressure", "C3"))]
        for rule, r, c in zip(RULES, results, ("C1", "C4")):
            saved[f"stars_z{z_s:g}_{rule}"] = r["stars"][:, j]
            lines.append((f"blocking: {rule}", median(r["stars"][:, j]), c, "-"))
        print(f"\nz = {z_s}:  slope {lo:.1f}-{hi:.1f}   slope all   log M*/M_h at each final mass")
        for name, stars, colour, style in lines:
            with np.errstate(divide="ignore"):
                print(f"  {name:28s} {slope(M, stars, lo, hi):8.2f}  {slope(M, stars, 0, 20):8.2f}    {np.round(np.log10(stars / M), 2)}")
            axis.loglog(M, stars, style, color=colour, marker=".", label=name)
        axis.set_title(f"z = {z_s:g}")
        axis.set_xlabel(r"M$_h$ [M$_\odot$]")
    print("\nfraction of cosmic time with infall blocked, median at each final mass")
    for rule, r in zip(RULES, results):
        print(f"  {rule:8s}", np.round([np.median(r["blocked"][m0 == m]) for m in masses], 2))
    axes[0].set_ylabel(r"M$_*$ [M$_\odot$]")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "shell_blocking.png", dpi=150)
    np.savez(OUT / "shell_blocking.npz", **saved)
    print(f"\nsaved {OUT / 'shell_blocking.png'}")


if __name__ == "__main__":
    main()
