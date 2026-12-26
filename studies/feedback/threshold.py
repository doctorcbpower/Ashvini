"""
The z = 7 haloes of calib.py with the disc surface density threshold on: gas sits in an exponential disc and only the part
above the threshold forms stars (ashvini/components/disc.py). Other parameters are the sweep's baseline, and eps_fb = 0.034,
the value that matched the simulation's stellar mass in the sweep. Occupation, stellar mass and metals kept are compared
with Arepo-Solas as in sweep.py. A threshold of 0 means none.

    python -m studies.feedback.threshold run [CPUS]    the runs, skipping what is saved: OUT/threshold/
    python -m studies.feedback.threshold score         the comparison, after run

The no-threshold row at baseline feedback is set 0 of the sweep, so `python -m studies.feedback.sweep run 0` comes first.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

from . import calib
from . import photo_events as pe
from . import reion_range as rr
from . import sweep as s
from .common import OUT

ROOT = OUT / "threshold"
SIGMA, EPS = (1.0, 5.0, 20.0), (0.1, 0.034)     # Msun/pc2; baseline and the sweep's stellar mass match
CASES = [(sig, eps) for sig in SIGMA for eps in EPS] + [(0.0, 0.034)]     # 0 = no threshold
BASE = {k: v[3] for k, v in s.PARAMS.items()}


def select(sig, eps):
    p = dict(BASE, eps_fb=eps)
    s.select(0, "z7", p)
    pe.RUNS = ROOT / f"sig{sig:g}_eps{eps:g}"
    pe.OVERRIDE.update({"disc.enabled": True, "disc.star_formation_law": "halo_free_fall",
                        "disc.critical_surface_density_Msun_pc2": sig})


def job(a):
    sig, eps, c = a
    select(sig, eps)
    pe.run(rr.CASE + (c,))


def score(eps):
    d, sim_z = np.load(calib.ROOT / "haloes.npz"), np.load(calib.ROOT / "metals.npz")
    r = pe.load(*rr.CASE)
    n = len(d["m0"])
    order = np.concatenate([np.arange(n)[c::pe.CHUNKS] for c in range(pe.CHUNKS)])
    a = {}
    for key in ("stars", "stars_metals", "gas_metals", "dust"):
        a[key] = np.empty(n)
        a[key][order] = r[key]
    M, particle, sim = d["m0"], float(d["particle"]), d["sim_stars"] / (1 - calib.R_SIM)
    occ = []
    for lo in (7.0, 7.5, 8.0, 8.5):
        b = (np.log10(M) >= lo) & (np.log10(M) < lo + 0.5)
        have = a["stars"][b] >= particle
        both = have & (d["sim_stars"][b] > 0)
        med = np.median(np.log10(a["stars"][b][both] / sim[b][both])) if both.sum() >= 5 else np.nan
        occ.append(f"{100*have.mean():4.0f}%/{100*np.mean(d['sim_stars'][b] > 0):3.0f}% {med:+.2f}")
    both = (d["sim_stars"] > 0) & (a["stars"] >= particle)
    dm = np.median(np.log10(a["stars"][both] / sim[both]))
    d75 = (np.log10(M) >= 7.5) & (np.log10(M) < 8.0)
    do = np.mean(a["stars"][d75] >= particle) - np.mean(d["sim_stars"][d75] > 0)
    b = both & (np.log10(M) >= 8.0)
    kept = (a["stars_metals"] + a["gas_metals"] + a["dust"])[b] / (BASE["metal_y"] * (1 + 0.004 / 0.06) * a["stars"][b])
    ks = np.median((sim_z["stars"] + sim_z["gas"])[b] / (calib.Y_SIM * sim[b]))
    return occ, dm, do, np.median(kept) / ks


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "run":
        todo = []
        for sig, eps in CASES:
            select(sig, eps)
            pe.RUNS.mkdir(parents=True, exist_ok=True)
            todo += [(sig, eps, c) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
        print(len(todo), "runs", flush=True)
        t = time.time()
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(job, todo))
        print(f"done in {(time.time()-t)/60:.1f} min")
    elif command == "score":
        print("sigma eps_fb | occupation Ashvini/sim, log M* diff: 1e7, 1e7.5, 1e8, 1e8.5 | all M* diff, occ7.5 diff, metals kept/sim")
        def show(label, eps):
            occ, dm, do, k = score(eps)
            print(f"{label:12s}|", " | ".join(occ), f"| {dm:+.2f} {do:+.2f} {k:.2f}")
        s.select(0, "z7", BASE)
        show("off  0.1", 0.1)
        for sig, eps in CASES:
            select(sig, eps)
            show(f"{sig:<4g} {eps}", eps)
    else:
        sys.exit(__doc__)
