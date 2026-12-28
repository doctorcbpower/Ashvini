"""
One set of assumptions across the whole mass range: Chabrier IMF, 44 per cent of the stellar mass returned to the gas, energy-driven
supernova wind (eps_fb = 0.1), free-fall star formation, z_reion = 7 (equilibrium UV suppression), H2 cooling gate at 7e5 Msun and
T_vir >= 1e4 K below z_reion, no black holes, no imposed inflow cut-off. No Lyman-Werner background and no photoionisation here.

    python -m studies.feedback.baseline [CPUS]

Dwarfs (10^7 to 10^10 Msun at z = 0) with individual supernovae in the event integrator, 10^9 to 10^13 on the grid; the two share
the histories at 10^9 to 10^10. M* is the surviving mass. Writes OUT/baseline.npz and baseline.png and prints a table.
Run `python -m papers.kravtsov2022.run` first.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config
from ashvini.components.gates import GatedStarFormation
from ashvini.integrators.events import EventIntegrator
from ashvini.integrators.grid import GridIntegrator
from papers.kravtsov2022 import run as R

from . import lowermass as low
from . import lowmass as l
from .common import OUT, forest, moster
from .envelope import behroozi13_mstar, behroozi19
from .trials import trees as massive_trees

Z_END = 0.1
RUNS = OUT / "baseline"
SETTINGS = {
    "sn.imf": "chabrier", "sn.m_sn_max": 100.0, "sn.lifetime_Z": 0.002, "sn.delay_distribution": "stellar_lifetimes",
    "sn.wind_model": "energy", "sn.eps_fb": 0.1, "sf.return_fraction": 0.44,
    "reion.UVB_enabled": True, "reion.z_reion": 7.0, "reion.form": "equilibrium",
    "events.cooling_mass": 7e5, "events.reionised_below_z": 7.0, "events.cooling_T_vir_reionised_K": 1e4,
    **{f"bh.seeding.{c}.enabled": False for c in ("pop3", "direct_collapse", "halo_mass_threshold")},
}
EVENT_MASSES = 10.0 ** np.array([7.5, 8.0, 8.5, 9.0, 9.5, 10.0])
N_EVENT = 40


def event_histories():
    a, b = low.trees(), l.trees()
    assert np.array_equal(a["z"], b["z"])
    hm, m0 = np.concatenate([a["hm"], b["hm"]]), np.concatenate([a["m0"], b["m0"]])
    pick = np.concatenate([np.where(np.isclose(m0, m, rtol=1e-3))[0][:N_EVENT] for m in EVENT_MASSES])
    return hm[pick], a["z"], m0[pick]


def event_run(i):
    warnings.filterwarnings("ignore")
    path = RUNS / f"event_{i:03d}.npz"
    if not path.is_file():
        hm, z, m0 = event_histories()
        keep = z >= Z_END - 1e-9
        it = EventIntegrator(config.override(**SETTINGS), sampler="stochastic", seed=[7, i])
        state, _ = it.run(hm[i:i + 1, keep], np.zeros((1, keep.sum())), z[keep])
        np.savez(path, mh=hm[i, keep][-1], ms=state.stars_mass[0, -1], m0=m0[i])
    d = np.load(path)
    return float(d["mh"]), float(d["ms"]), float(d["m0"])


def grid_run(z, mass, rate):
    warnings.filterwarnings("ignore")
    cfg = config.override(**SETTINGS)
    it = GridIntegrator(cfg)
    it.star_formation = GatedStarFormation(it.star_formation, cfg)
    state, _ = it.run(mass, rate, z)
    j = int(np.argmin(np.abs(z - Z_END)))
    return mass[:, j], state.stars_mass[:, j]


def main():
    cpus = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    RUNS.mkdir(parents=True, exist_ok=True)
    hm, z, m0 = event_histories()
    massive = massive_trees()
    shared = np.isin(np.round(np.log10(m0), 2), (9.0, 9.5, 10.0))
    zs, mass, rate = R.model_grid({"mass": hm[shared], "z": z}, 12000)
    overlap_mh, overlap_ms = grid_run(zs, mass, rate)
    high = [grid_run(zz, mm, rr) for zz, mm, rr, _ in massive]
    high_mh, high_ms = (np.concatenate([h[k] for h in high]) for k in (0, 1))
    with ProcessPoolExecutor(cpus) as pool:
        out = np.array(list(pool.map(event_run, range(len(m0)))))
    ev_mh, ev_ms, ev_m0 = out.T
    np.savez(OUT / "baseline.npz", ev_mh=ev_mh, ev_ms=ev_ms, ev_m0=ev_m0, overlap_mh=overlap_mh, overlap_ms=overlap_ms,
             overlap_m0=m0[shared], high_mh=high_mh, high_ms=high_ms)

    print(f"z = {Z_END}: medians of haloes with stars (occupied fraction)\n\nthe same histories in both integrators")
    for m in (1e9, 10 ** 9.5, 1e10):
        e, g = ev_ms[np.isclose(ev_m0, m, rtol=1e-3)], overlap_ms[np.isclose(m0[shared], m, rtol=1e-3)]
        med = lambda x: np.median(x[x >= 1]) if (x >= 1).any() else np.nan
        print(f"  log M_h(0) = {np.log10(m):.1f}   events {med(e):9.2e} ({np.mean(e >= 1):.2f})   grid {med(g):9.2e} "
              f"({np.mean(g >= 1):.2f})   log ratio {np.log10(med(e) / med(g)):+.2f}")

    targets = (("Moster 2018", moster), ("Behroozi 2013", behroozi13_mstar), ("Behroozi 2019", behroozi19))
    print("\nlog M_h(z)   source   median M*      " + "".join(f"{n:>15s}" for n, _ in targets) + "   (model / relation)")
    curves = {}
    for source, mh, ms, edges in (("events", ev_mh, ev_ms, np.arange(7.25, 10.3, 0.5)), ("grid", high_mh, high_ms, np.arange(10.25, 13.1, 0.5))):
        pts = []
        for lo in edges[:-1]:
            sel = (mh >= 10 ** lo) & (mh < 10 ** (lo + 0.5)) & (ms >= 1)
            if sel.sum() < 8:
                continue
            x, y = np.median(mh[sel]), np.median(ms[sel])
            pts.append((x, y))
            print(f"{np.log10(x):9.2f}   {source:7s} {y:10.2e}    " + "".join(f"{y / f(x, Z_END):15.2f}" for _, f in targets))
        curves[source] = np.array(pts)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.logspace(7.5, 13, 100)
    for (name, f), ls in zip(targets, ("-", "-.", ":")):
        ax.plot(x, f(x, Z_END), "k", ls=ls, label=name)
    for (source, pts), marker in zip(curves.items(), "os"):
        ax.plot(pts[:, 0], pts[:, 1], marker + "-", label=f"Ashvini, {source}")
    ax.set(xscale="log", yscale="log", xlabel=r"M$_h$ [M$_\odot$]", ylabel=r"M$_*$ [M$_\odot$]", ylim=(1, 1e12), title=f"z = {Z_END}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "baseline.png", dpi=150)
    print(f"\nsaved baseline.npz and baseline.png in {OUT}")


if __name__ == "__main__":
    main()
