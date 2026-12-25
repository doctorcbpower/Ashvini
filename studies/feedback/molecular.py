"""
The persistent bubble of accumulate.py and blocking.py with a disc star formation law in place of the free-fall law.

    python -m studies.feedback.molecular [molecular | threshold]    (after studies.feedback.accumulate, for the comparison)

    molecular   SFR from the molecular gas of the disc
    threshold   the free-fall law applied only to gas above disc.critical_surface_density_Msun_pc2

Only the star formation law changes (disc.star_formation_law "molecular", other disc settings at their defaults). The shell
still sees the gas spread through the halo; the disc enters through the star formation rate alone.
Writes OUT/shell_<law>.npz and .png.
"""
import sys
import warnings
from functools import partial
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.imf import sn_per_msun

from .accumulate import AccumulatingShell
from .blocking import Block, BlockingShell
from .common import OUT, moster
from .coupled import N_EACH, NoWind, slope

CASES = ("model's own feedback", "no stellar feedback", "one bubble, no pressure", "one bubble, pressure", "blocking: outside")


LAWS = {"molecular": "molecular", "threshold": "halo_free_fall"}      # name here: disc.star_formation_law


def run(law, case):
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium", "disc.enabled": True, "disc.star_formation_law": LAWS[law]})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z = d["hm"][pick], d["z"]
    t = utils.time_at_z(z)
    integrator = GridIntegrator(cfg)
    nu_SN = sn_per_msun(cfg.sn)
    shell = None
    if case.startswith("one bubble"):
        shell = AccumulatingShell(nu_SN, len(hm), case == "one bubble, pressure")
    elif case == "blocking: outside":
        shell = BlockingShell(nu_SN, len(hm), "outside")
    if shell is not None:
        shell.cosmic_time = t

    def edit(chain):
        if case != "model's own feedback":
            chain.replace("feedback", NoWind())
        if shell is not None:
            chain.insert_after("floors", shell)
            if isinstance(shell, BlockingShell):
                chain.insert_after("supply", Block(shell))

    integrator.edit_chain = edit
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    ejections = 0 if shell is None else len(shell.ejections)
    print(f"done: {case}; {ejections} ejections", flush=True)
    return {"m0": d["m0"][pick], "hm": hm, "z": z, "stars": state.stars_mass, "gas": state.gas_mass, "sfr": state.sfr}


def main(law="molecular"):
    with Pool(len(CASES)) as pool:
        results = pool.map(partial(run, law), CASES, chunksize=1)
    coupled, one = np.load(OUT / "shell_coupled.npz"), np.load(OUT / "shell_accumulate.npz")
    hm, z, m0 = results[0]["hm"], results[0]["z"], results[0]["m0"]
    masses = np.unique(m0)
    saved = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda x: np.array([np.median(x[m0 == m]) for m in masses])
        lines = [("Moster et al. (2018)", moster(M, z_s), "k", "-"),
                 ("free-fall: no feedback", median(coupled[f"stars_z{z_s:g}_no stellar feedback"]), "0.6", ":"),
                 ("free-fall: one bubble, pressure", median(one[f"stars_z{z_s:g}_one bubble, pressure"]), "C3", ":")]
        for case, r, colour in zip(CASES, results, ("C0", "0.4", "C2", "C3", "C1")):
            saved[f"stars_z{z_s:g}_{case}"] = r["stars"][:, j]
            lines.append((f"{law}: {case}", median(r["stars"][:, j]), colour, "-"))
        print(f"\nz = {z_s}:  slope {lo:.1f}-{hi:.1f}   slope all   log M*/M_h at each final mass")
        for name, stars, colour, style in lines:
            with np.errstate(divide="ignore"):
                print(f"  {name:36s} {slope(M, stars, lo, hi):8.2f}  {slope(M, stars, 0, 20):8.2f}    {np.round(np.log10(stars / M), 2)}")
                axis.loglog(M, stars, style, color=colour, marker=".", label=name)
        for case, r in zip(CASES, results):
            gas, sfr = median(r["gas"][:, j]), median(r["sfr"][:, j])
            with np.errstate(divide="ignore", invalid="ignore"):
                print(f"    {case:28s} M_gas/M_h {np.round(gas / M, 4)}   depletion Gyr {np.round(gas / sfr, 1)}")
        axis.set_title(f"z = {z_s:g}")
        axis.set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[0].set_ylabel(r"M$_*$ [M$_\odot$]")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"shell_{law}.png", dpi=150)
    np.savez(OUT / f"shell_{law}.npz", **saved)
    print(f"\nsaved {OUT / f'shell_{law}.png'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
