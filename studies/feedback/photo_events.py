"""
photo.py in the event integrator: supernovae and ionizing photons from individual sampled stars.

    python -m studies.feedback.photo_events          run what is missing, then analyse
    python -m studies.feedback.photo_events plot     analyse what has been run

The histories of lowermass.py (10^6 to 10^8.5 Msun) and the 10^9 ones of lowmass.py, 100 each, evolved to z = 0.1. The
ionizing photon rate is that of the massive stars still to explode (each with its own blackbody Q_H(m)), as in the referee
response (Stochastic_Occupation, src/stochocc/radiation.py); removal is as in photo.py. Stars below 8 Msun are ignored.

    sampler   "stochastic" (a Poisson number of supernova progenitors with masses drawn from the IMF) or its "smooth" control
    photo     off, "uniform" (1e4 K) or "hot" (2e4 K)
    feedback  none, or supernova energy-driven wind with eps_fb = 0.1
    uv        off, or on with z_reion = 8 (equilibrium form; T_vir >= 1e4 K also needed to form stars below z = 8)

Settings as in the discreteness paper's runs where the grid ones differ: Chabrier IMF, progenitors to 100 Msun with their
own lifetimes, H2 gate (M_h >= 7e5 Msun), no return of gas to the reservoir by dying stars (so M* is the mass formed).

The smooth control uses 20 representative masses released every 5 Myr, not the sampler's default 100 every 1 Myr, which
queues ~10^6 events per halo. In spot checks (10^6 to 10^9 Msun, with and without UV) M* agreed with the default to 0.02 dex.
"""
import sys
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.constants import Gyr_s, Msun_g
from ashvini.cosmology import PLANCK18
from ashvini.integrators.chain import Process
from ashvini.integrators.events import EventIntegrator
from ashvini.processes.halo_structure import virial_radius_velocity

from . import lowermass as low
from . import lowmass as l
from . import photo as ph
from .common import OUT

RUNS = OUT / "photo_events"
MASSES = np.append(low.MASSES, 1e9)
N_EACH, CHUNKS = 100, 20
SMOOTH = dict(K=20, dt_emit_myr=5.0)
EDIT = None      # a function of the integrator, applied before each run (set by lw.py)
OVERRIDE = {}    # config changes on top of settings() (set by sweep.py)
SAMPLERS, PHOTO, FEEDBACKS, UV = ("stochastic", "smooth"), ("off", "uniform", "hot"), ("none", "sn"), ("nouv", "uv")


class EventPhotoionization(Process):
    """After the stars of the substep are queued: ionized gas leaves a halo it is not bound to."""
    name = "photoionization"

    def __init__(self, variant):
        self.qfac, T = ph.VARIANTS[variant]
        self.cs = ph.sound_speed(T)
        self.reset()

    def reset(self):
        self.removed = 0.0

    def __call__(self, f):
        if f.halo_mass <= 0.0 or f.gas_new <= 0.0:
            return
        R_vir, V_vir = (float(x) for x in virial_radius_velocity(f.halo_mass * Msun_g, f.z, PLANCK18))
        if not ph.unbound(V_vir, self.cs):
            return
        stars = [(e[2], e[3]) for e in f.res.queue if e[2] > 0.0 and e[4] is None and e[7] is None]
        if not stars:
            return
        mass, weight = np.array(stars).T
        Q = np.sum(weight * np.interp(mass, _M, _Q))
        f_ion, leaving = ph.ionized_loss(Q, f.gas_new, R_vir, self.cs, self.qfac, f.dt * Gyr_s)
        gone = float(f_ion * leaving)
        self.removed += gone * f.gas_new
        f.gas_new, f.gas_metals_new, f.dust_new = f.gas_new * (1 - gone), f.gas_metals_new * (1 - gone), f.dust_new * (1 - gone)


_M = np.linspace(8.0, 100.0, 500)
_Q = ph.blackbody_Q(_M)


def settings(feedback, uv):
    s = {"sn.imf": "chabrier", "sn.delay_distribution": "stellar_lifetimes", "sn.m_sn_max": 100.0, "sn.lifetime_Z": 0.002,
         "sn.wind_model": "energy", "sn.eps_fb": 0.1 if feedback == "sn" else 0.0, "events.cooling_mass": 7e5,
         "reion.UVB_enabled": uv == "uv", "reion.z_reion": l.Z_REION}
    if uv == "uv":
        s.update({"events.reionised_below_z": l.Z_REION, "events.cooling_T_vir_reionised_K": l.T_ATOMIC})
    return config.override(**s)


def histories():
    a, b = np.load(OUT / "trees" / "lower_100.npz"), np.load(OUT / "trees" / "low_100.npz")
    assert np.array_equal(a["z"], b["z"])
    nine = np.isclose(b["m0"], 1e9)
    return np.concatenate([a["hm"], b["hm"][nine]]), a["z"], np.concatenate([a["m0"], b["m0"][nine]])


def path(job):
    return RUNS / ("_".join(map(str, job)) + ".npz")


def run(job):
    warnings.filterwarnings("ignore")
    sampler, photo, feedback, uv, chunk = job
    hm, z, m0 = histories()
    hm, m0 = hm[chunk::CHUNKS], m0[chunk::CHUNKS]
    keep = z >= 0.1 - 1e-9
    z, hm = z[keep], hm[:, keep]
    cfg = settings(feedback, uv)
    if OVERRIDE:
        cfg = config.override(cfg, **OVERRIDE)
    integ = EventIntegrator(cfg, sampler=sampler, seed=[chunk, SAMPLERS.index(sampler)],
                            sampler_kwargs=SMOOTH if sampler == "smooth" else None)
    if EDIT is not None:
        EDIT(integ)
    process = None
    if photo != "off":
        process = EventPhotoionization(photo)
        integ.substep_chain.insert_after("explosion_sampling", process)
    state, _ = integ.run(hm, np.zeros_like(hm), z)
    stars, gas = state.stars_mass[:, -1], state.gas_mass[:, -1]
    np.savez(path(job), m0=m0, stars=stars, gas=gas, explosions=integ.explosions,
             removed=0.0 if process is None else process.removed,
             stars_metals=state.stars_metals[:, -1], gas_metals=state.gas_metals[:, -1], dust=state.dust_mass[:, -1])
    print(f"saved {path(job).stem}", flush=True)


def load(sampler, photo, feedback, uv):
    parts = [np.load(path((sampler, photo, feedback, uv, c))) for c in range(CHUNKS)]
    return {k: np.concatenate([np.atleast_1d(p[k]) for p in parts]) for k in parts[0].files}


def jobs():
    return [(s, p, fb, uv, c) for s in SAMPLERS for p in PHOTO for fb in FEEDBACKS for uv in UV for c in range(CHUNKS)]


def analyse():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for row, uv in enumerate(UV):
        for col, feedback in enumerate(FEEDBACKS):
            ax = axes[row, col]
            for sampler in [s for s in SAMPLERS if all(path(j).is_file() for j in jobs() if j[0] == s)]:
                ref = load(sampler, "off", feedback, uv)
                for photo, colour in zip(PHOTO, ("0.3", "C0", "C3")):
                    r = load(sampler, photo, feedback, uv)
                    groups = [r["m0"] == m for m in MASSES]
                    lit = [np.mean(r["stars"][g] >= 1) for g in groups]
                    med, lo, hi, base, scatter = [], [], [], [], []
                    for g in groups:
                        s = r["stars"][g][r["stars"][g] >= 1]
                        t = ref["stars"][g][ref["stars"][g] >= 1]
                        med.append(np.median(s) if len(s) else np.nan)
                        base.append(np.median(t) if len(t) else np.nan)
                        scatter.append(np.subtract(*np.percentile(np.log10(s), [84, 16])) / 2 if len(s) > 2 else np.nan)
                    print(f"\n{sampler}, photo {photo}, {feedback}, {uv}   log M_h = {np.log10(MASSES)}")
                    print(f"  fraction with stars    {np.round(lit, 2)}")
                    print(f"  median M* of those     {['%.1e' % m for m in med]}")
                    print(f"  dlog10 from photo off  {np.round(np.log10(np.array(med) / np.array(base)), 2)}")
                    print(f"  scatter (16-84)/2      {np.round(scatter, 2)}")
                    ax.plot(MASSES, med, "-" if sampler == "stochastic" else "--", color=colour, marker=".",
                            label=f"{sampler}, photo {photo}")
            ax.set(xscale="log", yscale="log", title=f"{'UV background' if uv == 'uv' else 'no UV'}, {'supernovae' if feedback == 'sn' else 'no supernova wind'}")
    for ax in axes[1]:
        ax.set_xlabel(r"M$_h$ at z = 0 [M$_\odot$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"median M$_*$ formed, haloes with stars [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_photo_events.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_photo_events.png'}")


def main():
    if "plot" not in sys.argv[1:]:
        RUNS.mkdir(parents=True, exist_ok=True)
        todo = [j for j in jobs() if not path(j).is_file()]
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    analyse()


if __name__ == "__main__":
    main()
