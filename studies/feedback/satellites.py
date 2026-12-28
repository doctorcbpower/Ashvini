"""
Occupation against PEAK halo mass, for histories that stop growing at an infall redshift, to set beside the Milky Way
satellite constraint of Nadler et al. (2020), arXiv:1912.03303: half of haloes host a galaxy (M_V < 0) below a peak virial
mass of 8.5e7 Msun (95 per cent, an upper limit).

    python -m studies.feedback.satellites run [CPUS]    run what is missing
    python -m studies.feedback.satellites score         OUT/satellites/scores.csv

The model is the baseline of sweep.py (set 0), run by photo_events.py; nothing in the physics is new. Only the input merger
histories change: growth stops at z_inf, using variant() of papers/kravtsov2022/grumpy_comparison/satellite_histories.py,
so the mass there is the peak mass and no more gas is accreted. M_V is from magnitude() of papers/kravtsov2022/figures.py. There is no stripping of gas or stars and no host radiation. z_inf = None leaves the histories alone. "lw" uses
the gate of lw.py (mean background, no streaming) in place of the fixed H2 threshold.

The histories are those of isolated haloes, not of subhaloes, and their masses have not been converted to Nadler's
virial definition.
"""
import csv
import itertools
import sys
from multiprocessing import Pool

import numpy as np

from papers.kravtsov2022.figures import magnitude
from papers.kravtsov2022.grumpy_comparison.satellite_histories import variant as stop_growth

from . import lowmass as l
from . import lw
from . import photo_events as pe
from . import reion_range as rr
from . import sweep as s
from .common import OUT

ROOT = OUT / "satellites"
Z_INF, Z_REION, GATES = (None, 1.0, 2.0, 4.0), (6.0, 8.0), ("fixed", "lw")
VARIANTS = list(itertools.product(Z_INF, Z_REION, GATES))
M0_MAX = 3.2e9                          # largest z = 0 mass run: peak masses reach ~1e9 Msun for z_inf = 2
LIMITS = (1.0, 1e2, 1e3)                # Msun of surviving stars; 1e2 is about the faintest confirmable dwarf
NADLER, BIN, MIN_PER_BIN = 8.5e7, 0.25, 20


def histories(z_inf):
    """Every history of the low-mass trees up to M0_MAX, held fixed after z_inf; the third array is the peak mass."""
    a, b = np.load(OUT / "trees" / "lower_100.npz"), np.load(OUT / "trees" / "low_100.npz")
    assert np.array_equal(a["z"], b["z"])
    keep = b["m0"] <= M0_MAX
    hm, z = np.concatenate([a["hm"], b["hm"][keep]]), a["z"]
    hm = stop_growth(z, hm, np.zeros_like(hm), z_stop=z_inf)[0]          # the rates are not used by the event integrator
    return hm, z, np.max(hm[:, z >= 0.1 - 1e-9], axis=1)


def name(variant):
    z_inf, z_reion, gate = variant
    return f"inf{'none' if z_inf is None else f'{z_inf:g}'}_z{z_reion:g}_{gate}"


def select(variant):
    z_inf, z_reion, gate = variant
    s.select(0, "z0", {**{k: v[3] for k, v in s.PARAMS.items()}, "z_reion": z_reion})
    pe.histories = lambda: histories(z_inf)
    pe.RUNS = ROOT / name(variant)
    pe.EDIT = None
    if gate == "lw":
        can_form = lw.gate(l.Z_REION, 0.0)
        pe.EDIT = lambda integ: setattr(integ, "can_form_stars", can_form)


def job(args):
    variant, chunk = args
    select(variant)
    pe.run(rr.CASE + (chunk,))


def run(cpus):
    todo = []
    for variant in VARIANTS:
        select(variant)
        pe.RUNS.mkdir(parents=True, exist_ok=True)
        todo += [(variant, c) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
    print(f"{len(todo)} runs on {cpus} processes", flush=True)
    with Pool(cpus, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, todo))


def occupation(peak, mstar, limit):
    """Fraction with M* >= limit in bins of log peak mass, and where it first reaches one half (nan if it never does)."""
    x, mstar = np.log10(peak[peak > 0]), mstar[peak > 0]                    # no halo yet at z_inf: left out
    edges = np.arange(x.min(), x.max() + BIN, BIN)
    k = np.digitize(x, edges)
    bins = [k == i for i in np.unique(k) if (k == i).sum() >= MIN_PER_BIN]
    centre = np.array([x[g].mean() for g in bins])
    frac = np.maximum.accumulate([np.mean(mstar[g] >= limit) for g in bins])
    half = np.interp(0.5, frac, centre) if frac[0] < 0.5 <= frac[-1] else np.nan
    return half, np.interp(np.log10(NADLER), centre, frac)


def score():
    rows = []
    for variant in VARIANTS:
        select(variant)
        if not all(pe.path(rr.CASE + (c,)).is_file() for c in range(pe.CHUNKS)):
            continue
        r = pe.load(*rr.CASE)
        row = dict(zip(("z_inf", "z_reion", "gate"), variant))
        mstar = rr.SURVIVING * r["stars"]
        bright = (np.nan_to_num(magnitude(mstar), nan=8.0) < 0).astype(float)      # Nadler's cut, M_V < 0
        for label, value, limit in [("MV0", bright, 0.5)] + [(f"{x:g}", mstar, x) for x in LIMITS]:
            half, at_nadler = occupation(r["m0"], value, limit)
            row[f"log_half_{label}"], row[f"frac_at_nadler_{label}"] = round(float(half), 3), round(float(at_nadler), 3)
        rows.append(row)
        print(row)
    with open(ROOT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        run(int(a[1]) if len(a) > 1 else 9)
    elif a == ["score"]:
        score()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
