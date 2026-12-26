"""
Occupation at detection limits, and scatter in stellar mass, for every set of the sweep (sweep.py), from its saved z = 0
runs. No new runs.

    python -m studies.feedback.detection      needs `sweep run` for the sets in OUT/sweep/design.csv; unfinished ones are skipped

half_L        log10 of the halo mass at which half the histories have at least L Msun of surviving stars (nan if not reached)
scatter_M     half the 16-84 per cent range of log10 M* among haloes with stars (M* >= 1 Msun) at log10 halo mass M
                (nan if fewer than 20 have stars). With 100 histories per mass it is good to about 10 per cent.

Writes OUT/sweep/detection.csv and prints, for each quantity, its spread over the sets and how much of the variance of a
linear fit each parameter accounts for (in the log of the parameter, except z_reion), with the sign of the dependence. The
baseline, set 0, is left out of the fit.
"""
import csv

import numpy as np

from . import photo_events as pe
from . import reion_range as rr
from . import sweep as s

LIMITS = (1.0, 1e2, 1e3, 3e3)      # Msun of surviving stars
SCATTER_MASSES = 3                 # the largest halo masses
MIN_OCCUPIED = 20


def measure(i, p):
    s.select(i, "z0", p)
    r = pe.load(*rr.CASE)
    mstar, m0 = rr.SURVIVING * r["stars"], r["m0"]
    out = {}
    for limit in LIMITS:
        frac = np.array([np.mean(mstar[m0 == m] >= limit) for m in pe.MASSES])
        out[f"half_{limit:g}"] = np.interp(0.5, np.maximum.accumulate(frac), np.log10(pe.MASSES)) if frac.max() >= 0.5 else np.nan
    for m in pe.MASSES[-SCATTER_MASSES:]:
        x = mstar[(m0 == m) & (mstar >= 1)]
        low, high = np.percentile(np.log10(x), [16, 84]) if len(x) >= MIN_OCCUPIED else (np.nan, np.nan)
        out[f"scatter_{np.log10(m):.1f}"] = (high - low) / 2
    return out


def main():
    design = s.read_design()
    sets = [i for i, p in sorted(design.items()) if s.finished(i, "z0", p)]
    rows = {i: measure(i, design[i]) for i in sets}
    keys = list(rows[sets[0]])
    with open(s.ROOT / "detection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", *s.PARAMS, *keys])
        w.writerows([i, *design[i].values(), *rows[i].values()] for i in sets)

    fitted = [i for i in sets if i != 0]
    x = np.array([[np.log10(design[i][k]) if log else design[i][k] for k, (_, _, log, _) in s.PARAMS.items()] for i in fitted])
    print(f"{len(sets)} sets; saved {s.ROOT / 'detection.csv'}")
    for key in keys:
        y = np.array([rows[i][key] for i in fitted])
        ok = np.isfinite(y)
        if ok.sum() <= len(s.PARAMS) + 1:
            print(f"{key:12s} too few sets to fit ({ok.sum()})")
            continue
        z = (x[ok] - x.mean(0)) / x.std(0)
        a = np.c_[np.ones(ok.sum()), z]
        c = np.linalg.lstsq(a, y[ok], rcond=None)[0]
        share = c[1:] ** 2 * z.var(0) / y[ok].var()
        print(f"{key:12s} n={ok.sum():2d} min/median/max={np.round(np.percentile(y[ok], [0, 50, 100]), 2)}"
              f" R2={1 - np.var(y[ok] - a @ c) / y[ok].var():.2f}",
              " ".join(f"{p}:{v:.2f}({'+' if w > 0 else '-'})" for p, v, w in zip(s.PARAMS, share, c[1:])))


if __name__ == "__main__":
    main()
