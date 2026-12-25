"""
Low-mass haloes, 10^9 to 10^10 Msun, with many histories: scatter, dark haloes and the slope, with and without reionization.

    python -m studies.feedback.lowmass          run what is missing, then analyse
    python -m studies.feedback.lowmass plot     analyse what has been run

100 histories at each of five final masses. Star formation "default" or "molecular"; feedback none, the model's mass-loaded
wind, or the bubble (internal pressure); UV background off, or on with z_reion = 8 in either of the model's two forms,
"equilibrium" (mass and redshift only) or "rate_dependent" (the default; also depends on the growth rate, and on the tree
time step, docs/UV_SUPPRESSION_AUDIT.md). Gas at once, central
inputs, stellar return 0.44. Each run is kept in OUT/lowmass/.

Cooling thresholds as in the discreteness paper (papers/stochocc/parity): no stars form while the halo is below the threshold,
though it still receives gas.
    "HI"  T_vir >= 1e4 K (atomic cooling)
    "H2"  M_h >= 7e5 Msun (molecular hydrogen)
and, with the UV background on, T_vir >= 1e4 K as well below z = 8, for both. The event integrator has these (events.*); the
grid integrator does not, so they are applied here in the same way.
"""
import signal
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.constants import Msun_g
from ashvini.cosmology import PLANCK18
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.cooling import cooling_halo_mass_threshold

from . import reservoir as base
from .common import OUT, forest, moster
from .coupled import NoWind
from .envelope import behroozi19

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "papers" / "hzbh" / "scripts"))
from gen_shmr_highz_compare import behroozi13_mstar, moster13_mstar  # noqa: E402

RUNS = OUT / "lowmass"
MASSES = 10.0 ** np.array([9.0, 9.25, 9.5, 9.75, 10.0])
N_EACH, CHUNKS, LIMIT = 100, 5, 60
LAWS, FEEDBACKS, UV = ("default", "molecular"), ("none", "wind", "bubble"), ("uv", "nouv", "uvrate")
DARK = 1e3      # Msun: below this a halo is counted as dark
GATES = ("HI", "H2")
EXTRA = []      # further processes for the chain, set by photo.py
NAMES = {"uv": "UV equilibrium", "nouv": "no UV", "uvrate": "UV rate-dependent"}
Z_REION, T_ATOMIC, M_H2 = 8.0, 1e4, 7e5


class Gate(Process):
    """After "star_formation": no stars in a halo that cannot cool."""
    name = "cooling_threshold"

    def __init__(self, gate, uv):
        self.gate, self.uv = gate, uv

    def __call__(self, f):
        can = cooling_halo_mass_threshold(np.asarray(f.halo_mass, dtype=float) * Msun_g, f.z, PLANCK18,
                                          mass=M_H2 * Msun_g if self.gate == "H2" else None, T_vir_K=T_ATOMIC,
                                          reionised_below_z=Z_REION if self.uv else None, T_vir_reionised_K=T_ATOMIC)
        f.k = np.where(can > 0.0, f.k, 0.0)


def trees():
    return forest("low_100", MASSES, N_EACH, 1e-3, 1)


def path(job):
    return RUNS / ("_".join(map(str, job)) + ".npz")


def run(job):
    warnings.filterwarnings("ignore")
    law, feedback, uv, gate, chunk = job
    settings = {"reion.z_reion": Z_REION, "reion.form": "rate_dependent" if uv == "uvrate" else "equilibrium", "reion.UVB_enabled": uv != "nouv", "sf.return_fraction": base.RETURN}
    if law == "molecular":
        settings.update({"disc.enabled": True, "disc.star_formation_law": "molecular"})
    cfg = config.override(**settings)
    d = trees()
    hm, z = d["hm"][chunk::CHUNKS], d["z"]
    t = utils.time_at_z(z)
    dropped = []
    advance = base.advance

    def guarded(*args):
        def stop(*_):
            raise TimeoutError

        signal.signal(signal.SIGALRM, stop)
        signal.alarm(LIMIT)
        try:
            return advance(*args)
        except TimeoutError:
            dropped.append(1)
            return None
        finally:
            signal.alarm(0)

    base.advance = guarded
    bubble = None
    if feedback == "bubble":
        bubble = base.Bubble(cfg, len(hm), None)
        bubble.cosmic_time = t

    def edit(chain):
        if feedback != "wind":
            chain.replace("feedback", NoWind())
        chain.insert_after("star_formation", Gate(gate, uv != "nouv"))
        for process in EXTRA:
            chain.insert_after("floors", process)
        if bubble is not None:
            chain.insert_after("floors", bubble)

    integrator = GridIntegrator(cfg)
    integrator.edit_chain = edit
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    base.advance = advance
    at = lambda zz: int(np.argmin(np.abs(z - zz)))
    np.savez(path(job), m0=d["m0"][chunk::CHUNKS], halo=hm[:, at(0.1)], stars=state.stars_mass[:, at(0.1)],
             stars_z4=state.stars_mass[:, at(4.0)], gas=state.gas_mass[:, at(0.1)])
    print(f"saved {path(job).stem}; bubble steps dropped: {len(dropped)}", flush=True)


def load(law, feedback, uv, gate):
    parts = [np.load(path((law, feedback, uv, gate, c))) for c in range(CHUNKS)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def analyse():
    logm = np.log10(MASSES)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    print("medians are over all haloes; slope fitted to the five medians in log M* - log M_h (M_h at z = 0.1)")
    for row, law in enumerate(LAWS):
        for col, feedback in enumerate(FEEDBACKS):
            ax = axes[row, col]
            for (gate, uv), colour in zip([(g, u) for g in GATES for u in UV], ("C0", "0.6", "C2", "C3", "C1", "C4")):
                r = load(law, feedback, uv, gate)
                groups = [r["m0"] == m for m in np.unique(r["m0"])]
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = np.array([np.median(np.log10(r["halo"][g])) for g in groups])
                    log_stars = np.log10(np.maximum(r["stars"], 1.0))
                    med = np.array([np.median(log_stars[g]) for g in groups])
                    p16, p84 = (np.array([np.percentile(log_stars[g], q) for g in groups]) for q in (16, 84))
                    dark = [np.mean(r["stars"][g] < DARK) for g in groups]
                    late = [np.median(1 - r["stars_z4"][g] / np.maximum(r["stars"][g], 1.0)) for g in groups]
                    gas = [np.median(r["gas"][g] / np.maximum(r["stars"][g], 1.0)) for g in groups]
                print(f"\n{law}, {feedback}, {gate}, {NAMES[uv]}: slope {np.polyfit(x, med, 1)[0]:.2f}")
                print(f"  log M*/M_h          {np.round(med - x, 2)}")
                print(f"  scatter (16-84)/2   {np.round((p84 - p16) / 2, 2)}")
                print(f"  dark fraction       {np.round(dark, 2)}")
                print(f"  fraction after z=4  {np.round(late, 2)}")
                print(f"  gas / M*            {np.round(gas, 1)}")
                ax.scatter(r["halo"], np.maximum(r["stars"], 1.0), s=3, color=colour, alpha=0.3, lw=0)
                ax.plot(10**x, 10**med, color=colour, marker="o", lw=2, label=f"{gate}, {NAMES[uv]}")
            M = np.logspace(8.9, 10.05, 40)
            for name, f, style in (("Moster 2013", moster13_mstar, "k-."), ("Moster 2018", moster, "k-"),
                                   ("Behroozi 2013", behroozi13_mstar, "k--"), ("Behroozi 2019", behroozi19, "k:")):
                ax.plot(M, f(M, 0.1), style, lw=1.2, label=name)
            ax.set(xscale="log", yscale="log", title=f"{law} law, {feedback}", ylim=(10, 3e8))
    ref = load("default", "none", "uv", "HI")
    target_x = np.array([np.median(np.log10(ref["halo"][ref["m0"] == m])) for m in MASSES])
    print(f"\nat log M_h = {np.round(target_x, 2)}")
    for name, f in (("Moster 2013", moster13_mstar), ("Moster 2018", moster), ("Behroozi 2013", behroozi13_mstar),
                    ("Behroozi 2019", behroozi19)):
        v = np.log10(f(10**target_x, 0.1))
        print(f"  {name:14s} {np.round(v - target_x, 2)}  slope {np.polyfit(target_x, v, 1)[0]:.2f}")
    print(f"  DarkLight v1   {np.round(1.76 * target_x - 10.7 - target_x, 2)}  slope 1.76; scatter {np.round(2.59 - 0.227 * target_x, 2)}")
    for ax in axes[1]:
        ax.set_xlabel(r"M$_h$ [M$_\odot$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"M$_*$ [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_lowmass.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_lowmass.png'}")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    if "plot" not in sys.argv[1:]:
        trees()
        jobs = [(law, fb, uv, gate, c) for law in LAWS for fb in FEEDBACKS for uv in UV for gate in GATES for c in range(CHUNKS)]
        todo = sorted((j for j in jobs if not path(j).is_file()), key=lambda j: j[1] == "bubble")
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    analyse()


if __name__ == "__main__":
    main()
