"""
The shell of spread.py coupled into the grid integrator, and the stellar-to-halo mass relation that results.

    python -m studies.feedback.coupled

The supernova wind of the model is switched off. Instead, every b x T_FB the stars formed since the last episode drive one
shell (injection over T_FB) into the gas reservoir, spread as f_g = M_gas / M_h in the isothermal halo. If it passes R_vir
all the gas, with its metals and dust, leaves and does not return; otherwise nothing happens. The black hole and its wind,
supply and star formation are the model's own. Compared with the model's own feedback, no stellar feedback, and Moster et al.
Writes OUT/shell_coupled.npz and .png.
"""
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.constants import Z_SUN
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.imf import sn_per_msun

from .common import OUT, moster
from .histories import T_FB_GYR
from .shell import Shell
from .spread import solve

N_EACH = 10                  # histories per final mass
BOOSTS = (1, 10, 100)
CASES = ["model's own feedback", "no stellar feedback"] + [(p, b) for p in (True, False) for b in BOOSTS]


def label(case):
    return case if isinstance(case, str) else f"shell, {'pressure' if case[0] else 'no pressure'}, b = {case[1]}"


class NoWind(Process):
    name = "feedback"

    def __call__(self, f):
        f.ML, f.wind_sfr, f.feedback_type = 0.0, 0.0, "no"


class ShellEjection(Process):
    name = "shell_ejection"

    def __init__(self, nu_SN, n_halos, pressure, boost):
        self.nu_SN, self.pressure, self.period = nu_SN, pressure, boost * T_FB_GYR
        self.stars, self.t = np.zeros(n_halos), None
        self.cosmic_time = None          # set by the caller
        self.episodes = self.ejections = 0

    def __call__(self, f):
        self.stars += f.stars_formed
        t0, t1 = self.cosmic_time[f.j - 1], self.cosmic_time[f.j]
        if int(t1 / self.period) == int(t0 / self.period):
            return
        out_of = np.zeros(len(self.stars), dtype=bool)
        for i in np.flatnonzero((self.stars > 0) & (f.gas_new > 0) & (f.halo_mass > 0)):
            gas = f.gas_new[i]
            shell = Shell(f.z, np.log10(f.halo_mass[i]), gas / f.halo_mass[i], self.stars[i], self.nu_SN)
            out = solve(shell, f.gas_metals_new[i] / gas / Z_SUN, self.pressure)
            out_of[i] = out is not None and out["R"].max() >= shell.R_vir
            self.episodes += 1
        self.ejections += int(out_of.sum())
        self.stars[:] = 0.0
        f.gas_new = np.where(out_of, 0.0, f.gas_new)
        f.gas_metals_new = np.where(out_of, 0.0, f.gas_metals_new)
        f.dust_new = np.where(out_of, 0.0, f.dust_new)


def run(case):
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z = d["hm"][pick], d["z"]
    t = utils.time_at_z(z)
    integrator = GridIntegrator(cfg)
    shell = None
    if case != "model's own feedback":
        if case != "no stellar feedback":
            shell = ShellEjection(sn_per_msun(cfg.sn), len(hm), *case)
            shell.cosmic_time = t

        def edit(chain):
            chain.replace("feedback", NoWind())
            if shell is not None:
                chain.insert_after("floors", shell)
        integrator.edit_chain = edit
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    counts = (0, 0) if shell is None else (shell.episodes, shell.ejections)
    print(f"done: {label(case)}; {counts[0]} episodes, {counts[1]} ejections", flush=True)
    return {"m0": d["m0"][pick], "hm": hm, "z": z, "stars": state.stars_mass, "counts": counts}


def slope(m_halo, m_star, lo, hi):
    """d log M* / d log M_h of the medians at each final mass, fitted between 10^lo and 10^hi."""
    k = (np.log10(m_halo) > lo - 0.05) & (np.log10(m_halo) < hi + 0.05)
    if np.any(m_star[k] <= 0):
        return np.nan
    return np.polyfit(np.log10(m_halo[k]), np.log10(m_star[k]), 1)[0]


def main():
    with Pool(len(CASES)) as pool:
        results = pool.map(run, CASES, chunksize=1)
    hm, z, m0 = results[0]["hm"], results[0]["z"], results[0]["m0"]
    masses = np.unique(m0)
    saved = {"hm": hm[:, ::100], "z": z[::100], "m0": m0}
    print("\nslope d log M*/d log M_h and M*/M_h of the median history at each final mass")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        target = moster(M, z_s)
        lo, hi = np.log10(M[1]), np.log10(M[3])
        print(f"\nz = {z_s}: median halo masses log {np.round(np.log10(M), 2)}")
        print(f"  {'':34s} slope {lo:.1f}-{hi:.1f}   slope all    log M*/M_h at each mass")
        print(f"  {'Moster et al. (2018)':34s}  {slope(M, target, lo, hi):8.2f}     {slope(M, target, 0, 20):8.2f}    "
              f"{np.round(np.log10(target / M), 2)}")
        axis.loglog(M, target, "k", lw=2, label="Moster et al. (2018)")
        for case, r in zip(CASES, results):
            stars = np.array([np.median(r["stars"][m0 == m, j]) for m in masses])
            with np.errstate(divide="ignore"):
                print(f"  {label(case):34s}  {slope(M, stars, lo, hi):8.2f}     {slope(M, stars, 0, 20):8.2f}    "
                      f"{np.round(np.log10(stars / M), 2)}")
            style = "-" if isinstance(case, str) else ("--" if case[0] else ":")
            colour = {"model's own feedback": "C0", "no stellar feedback": "0.5"}.get(case) if isinstance(case, str) \
                else {1: "C4", 10: "C3", 100: "C1"}[case[1]]
            axis.loglog(M, stars, style, color=colour, marker=".", label=label(case))
            saved[f"stars_z{z_s:g}_{label(case)}"] = r["stars"][:, j]
        axis.set_title(f"z = {z_s:g}")
        axis.set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[0].set_ylabel(r"M$_*$ [M$_\odot$]")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "shell_coupled.png", dpi=150)
    np.savez(OUT / "shell_coupled.npz", **saved)
    print(f"\nsaved {OUT / 'shell_coupled.png'}")


if __name__ == "__main__":
    main()
