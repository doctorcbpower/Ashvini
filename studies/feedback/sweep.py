"""
A Latin hypercube over the parameters the dwarf runs have held fixed, each set scored the same way. Built for a job array
(ozstar/), runs on any machine, and skips what is already saved.

    python -m studies.feedback.sweep design            write OUT/sweep/design.csv (set 0 is the baseline)
    python -m studies.feedback.sweep run SET [CPUS]    the runs of one set
    python -m studies.feedback.sweep collect           scores of the finished sets: OUT/sweep/scores.csv and .png

The ranges in PARAMS are a choice, to be edited before the first run: not fitted, and none has a formal derivation.

    eps_fb     fraction of supernova energy that drives the wind                       baseline 0.1
    eps_sf     star formation efficiency per free-fall time of the halo                baseline 0.015
    z_reion    reionisation, z = 0 runs only                                           baseline 8
    metal_y    metals mixed into the gas per unit mass formed, yield x (1 - fraction lost directly); the two cannot be told
               apart here, so they are one number. Dust yield is scaled with it        baseline 0.06
    m_h2       halo mass for H2 cooling                                                baseline 7e5 Msun

Each set is two groups of runs (sampled stars, photoionisation at 1e4 K, supernova wind, UV background):
    z0    700 histories, 10^6 to 10^9 Msun at z = 0: half-occupation mass, M* at 10^9 Msun, offset from Kirby et al. (2013)
          (Z against [Fe/H], so indicative)
    z7    the 495 haloes of calib.py with z_reion fixed at 10, as the closest to the simulation's UV background: occupation,
          M* and metals kept, against Arepo-Solas (whose IMF has a jump at 1 Msun: an interim target)
Common random seeds across sets.
"""
import csv
import sys
import time
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

from ashvini.constants import Z_SUN

from . import calib
from . import lowmass as l
from . import photo_events as pe
from . import reion_range as rr
from .common import OUT

ROOT = OUT / "sweep"
N_SETS, SEED, Z_REION_Z7 = 64, 1, 10.0
#          name: (low, high, sample in log, baseline)
PARAMS = {"eps_fb": (0.02, 0.3, True, 0.1),
          "eps_sf": (0.005, 0.05, True, 0.015),
          "z_reion": (6.0, 9.0, False, 8.0),
          "metal_y": (0.01, 0.06, True, 0.06),
          "m_h2": (3e5, 3e6, True, 7e5)}
_HISTORIES = pe.histories


def design():
    u = qmc.LatinHypercube(d=len(PARAMS), seed=SEED).random(N_SETS)
    rows = [[v[3] for v in PARAMS.values()]]
    for point in u:
        rows.append([float(10 ** (np.log10(a) + x * np.log10(b / a)) if log else a + x * (b - a)) for x, (a, b, log, _) in zip(point, PARAMS.values())])
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "design.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", *PARAMS])
        w.writerows([i, *(f"{v:.6g}" for v in row)] for i, row in enumerate(rows))
    print(f"{len(rows)} sets written to {ROOT / 'design.csv'}")


def read_design():
    with open(ROOT / "design.csv") as f:
        return {int(r.pop("set")): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}


def select(i, group, p):
    """Point photo_events at set i; group is "z0" or "z7"."""
    l.Z_REION = p["z_reion"] if group == "z0" else Z_REION_Z7
    pe.histories = _HISTORIES if group == "z0" else calib.histories
    pe.RUNS = ROOT / f"set{i:03d}" / group
    pe.EDIT = None
    pe.OVERRIDE = {"sn.eps_fb": p["eps_fb"], "sf.efficiency": p["eps_sf"], "events.cooling_mass": p["m_h2"],
                   "metals.Z_yield": p["metal_y"], "dust.dust_yield": 0.004 * p["metal_y"] / 0.06}


def job(args):
    i, group, chunk, p = args
    select(i, group, p)
    pe.run(rr.CASE + (chunk,))


def run(i, cpus):
    p = read_design()[i]
    todo = []
    for group in ("z0", "z7"):
        select(i, group, p)
        pe.RUNS.mkdir(parents=True, exist_ok=True)
        todo += [(i, group, c, p) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
    print(f"set {i} {p}: {len(todo)} runs on {cpus} processes", flush=True)
    start = time.time()
    with Pool(cpus, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, todo))
    print(f"set {i} done in {(time.time() - start) / 60:.1f} min", flush=True)


def finished(i, group, p):
    select(i, group, p)
    return all(pe.path(rr.CASE + (c,)).is_file() for c in range(pe.CHUNKS))


def score(i, p):
    out = {}
    select(i, "z0", p)
    r = pe.load(*rr.CASE)
    mstar, m0 = rr.SURVIVING * r["stars"], r["m0"]
    frac = np.array([np.mean(mstar[m0 == m] >= 1) for m in pe.MASSES])
    out["half_occupied"] = 10 ** np.interp(0.5, np.maximum.accumulate(frac), np.log10(pe.MASSES)) if frac.max() >= 0.5 else np.nan
    top = mstar[(m0 == pe.MASSES[-1]) & (mstar >= 1)]
    out["mstar_1e9"] = np.median(top) if len(top) else np.nan
    k = mstar >= 5e3
    kirby = -1.69 + 0.30 * np.log10(mstar[k] / 1e6)
    out["kirby_offset"] = np.median(np.log10(r["stars_metals"][k] / r["stars"][k] / Z_SUN) - kirby) if k.sum() >= 10 else np.nan

    d, sim_z = np.load(calib.ROOT / "haloes.npz"), np.load(calib.ROOT / "metals.npz")
    select(i, "z7", p)
    r = pe.load(*rr.CASE)
    n = len(d["m0"])
    order = np.concatenate([np.arange(n)[c::pe.CHUNKS] for c in range(pe.CHUNKS)])
    a = {}
    for key in ("stars", "stars_metals", "gas_metals", "dust"):
        a[key] = np.empty(n)
        a[key][order] = r[key]
    M, particle, sim = d["m0"], float(d["particle"]), d["sim_stars"] / (1 - calib.R_SIM)
    for lo in (7.5, 8.0):
        b = (np.log10(M) >= lo) & (np.log10(M) < lo + 0.5)
        out[f"occ_z7_{lo:g}_minus_sim"] = np.mean(a["stars"][b] >= particle) - np.mean(d["sim_stars"][b] > 0)
    both = (d["sim_stars"] > 0) & (a["stars"] >= particle)
    out["logmstar_z7_minus_sim"] = np.median(np.log10(a["stars"][both] / sim[both])) if both.sum() >= 5 else np.nan
    b = both & (np.log10(M) >= 8.0)
    if b.sum() >= 5:
        kept = (a["stars_metals"] + a["gas_metals"] + a["dust"])[b] / (p["metal_y"] * (1 + 0.004 / 0.06) * a["stars"][b])
        kept_sim = (sim_z["stars"] + sim_z["gas"])[b] / (calib.Y_SIM * sim[b])
        out["kept_over_sim"] = np.median(kept) / np.median(kept_sim)
    else:
        out["kept_over_sim"] = np.nan
    return out


def collect():
    rows = []
    for i, p in sorted(read_design().items()):
        if finished(i, "z0", p) and finished(i, "z7", p):
            rows.append({"set": i, **p, **score(i, p)})
    if not rows:
        sys.exit("no finished sets")
    with open(ROOT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    names = [k for k in rows[0] if k != "set" and k not in PARAMS]
    fig, axes = plt.subplots(len(names), len(PARAMS), figsize=(2.6 * len(PARAMS), 2.1 * len(names)), sharex="col", sharey="row", squeeze=False)
    for r, name in enumerate(names):
        for c, par in enumerate(PARAMS):
            ax = axes[r, c]
            ax.plot([x[par] for x in rows], [x[name] for x in rows], ".", color="0.4")
            if rows[0]["set"] == 0:
                ax.plot(rows[0][par], rows[0][name], "o", color="C3")
            if PARAMS[par][2]:
                ax.set_xscale("log")
        axes[r, 0].set_ylabel(name, fontsize=8)
        if name in ("half_occupied", "mstar_1e9"):
            axes[r, 0].set_yscale("log")
    for c, par in enumerate(PARAMS):
        axes[-1, c].set_xlabel(par)
    fig.tight_layout()
    fig.savefig(ROOT / "scores.png", dpi=130)
    print(f"{len(rows)} sets; saved {ROOT / 'scores.csv'} and {ROOT / 'scores.png'}")
    print({k: round(float(rows[0][k]), 3) for k in names})


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "design":
        design()
    elif command == "run":
        run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 9)
    elif command == "collect":
        collect()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
