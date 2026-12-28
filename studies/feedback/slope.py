"""
Can the slope of the stellar-to-halo mass relation be predicted from the mass-loading formula alone?

    python -m studies.feedback.slope      (reads the OUT/<study>.npz that studies.feedback.trials saved)

For the recipes with a closed-form loading, (1 - R + eta) dM* = (1 - R) f_b dM_h is integrated from nothing and its slope over
10^10.5 - 10^11.5 Msun compared with the slope of the full model run. All recipes share the grid integrator and the
Kravtsov & Manwadkar set-up of trials.py, so this is not independent of that framework.

    python -m studies.feedback.slope bubble

The persistent bubble has no formula for its loading. It is driven by supernova energy, so it is set beside the prediction
for an energy-driven wind, over a range of coupling since the bubble's is not known in advance. Reads the saved runs of
reservoir.py, heating.py and coupled.py (10 histories at each of 6 masses, SN from a Salpeter IMF).
"""
import sys

import numpy as np

from ashvini import config
from ashvini.components.wind_model import make_wind_model
from papers.kravtsov2022 import run as R
from studies.feedback import trials as T
from studies.feedback.common import OUT
from studies.feedback.coupled import N_EACH, slope
RET = 0.44
def measured(d, j, lo=10.5, hi=11.5):
    mh, ms = d["mh"][:, j], d["ms"][:, j]
    k = (mh >= 10**lo) & (mh < 10**hi) & (ms > 0)
    return float(np.polyfit(np.log10(mh[k]), np.log10(ms[k]), 1)[0]) if k.sum() > 30 else np.nan

FB = 0.157                  # cosmic baryon fraction; 0.14 to 0.17 changes the comparison by less than 0.05

def predicted(case, d, j, z, lo=10.5, hi=11.5):
    """(1 - R + eta) dM* = (1 - R) f_b dM_h integrated from nothing, with the recipe's own eta; nothing from the run is used."""
    cfg = config.override(**{**R.FIDUCIAL, **case.overrides})
    wind = make_wind_model(cfg)
    one = lambda v: float(np.squeeze(v))
    if cfg.sn.wind_model == "stellar_mass":
        ms = np.concatenate([[0.0], np.logspace(0, 12.5, 6000)])
        eta = np.array([one(wind.mass_loading(z, np.array([1e11]), np.array([0.0]), stellar_mass=np.array([max(x, 1.0)]))) for x in ms])
        mh = np.concatenate([[0.0], np.cumsum(np.diff(ms) * (1 - RET + 0.5 * (eta[1:] + eta[:-1])))]) / ((1 - RET) * FB)
    else:
        mh = np.concatenate([[0.0], np.logspace(6, 13, 4000)])
        eta = np.array([one(wind.mass_loading(z, np.array([max(x, 1e6)]), np.array([0.0]))) for x in mh])
        rate = (1 - RET) * FB / (1 - RET + eta)
        ms = np.concatenate([[0.0], np.cumsum(np.diff(mh) * 0.5 * (rate[1:] + rate[:-1]))])
    x = np.arange(lo, hi + 0.01, 0.05)
    y = np.log10(np.interp(10**x, mh, ms))
    return float(np.polyfit(x, y, 1)[0])

def main():
    cases = {c.name: c for v in T.studies().values() for c in v}
    data = {}
    for study in T.studies():
        d = np.load(OUT / f"{study}.npz")
        for k in d.files:
            n, key = k.split("|"); data.setdefault((study, n), {})[key] = d[k]
    simple = [(s, n) for (s, n) in data if (s == "scaling") or n in ("energy, none", "momentum, none", "fiducial, none", "fiducial, no cut-off")]
    for j, z in ((0, 0.1), (3, 2.0)):
        rows = [(s, n, predicted(cases[n], data[s, n], j, z), measured(data[s, n], j)) for s, n in simple]
        p = np.array([r[2] for r in rows]); m = np.array([r[3] for r in rows]); ok = np.isfinite(m) & np.isfinite(p)
        d = m[ok] - p[ok]
        print(f"\nz={z}: {ok.sum()} simple recipes; predicted {p[ok].min():.2f}-{p[ok].max():.2f}, measured {m[ok].min():.2f}-{m[ok].max():.2f}")
        print(f"  measured-predicted median {np.median(d):+.2f}, 16-84 {np.percentile(d,16):+.2f} {np.percentile(d,84):+.2f}, rms {np.sqrt(np.mean(d**2)):.2f}, corr {np.corrcoef(p[ok], m[ok])[0,1]:.2f}")
        for lab, sel in (("eta_c=0", lambda n: n.endswith("eta_c 0.0")), ("eta_c=4.5", lambda n: n.endswith("eta_c 4.5")), ("energy/momentum", lambda n: n.startswith(("energy", "momentum")))):
            k = np.array([sel(r[1]) for r in rows]) & ok
            if k.sum(): print(f"  {lab:16s} n={k.sum():2d} median diff {np.median((m-p)[k]):+.2f} rms {np.sqrt(np.mean((m-p)[k]**2)):.2f} corr {np.corrcoef(p[k], m[k])[0,1] if k.sum()>2 else np.nan:.2f}")
        for r in sorted(rows, key=lambda r: r[2])[::4]:
            print(f"    {r[1]:34s} pred {r[2]:.2f} meas {r[3]:.2f}")
        allm = np.array([measured(v, j) for v in data.values()]); allm = allm[np.isfinite(allm)]
        print(f"  all {len(allm)} recipes: measured slope {allm.min():.2f} / {np.median(allm):.2f} / {allm.max():.2f}")
        for study in T.studies():
            a = np.array([measured(v, j) for (s, n), v in data.items() if s == study])
            print(f"    {study:16s} {np.nanmin(a):.2f} - {np.nanmax(a):.2f}")


def bubble():
    """Slopes of every saved bubble run, against the energy-driven prediction."""
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z, m0 = d["hm"][pick], d["z"], d["m0"][pick]
    masses = np.unique(m0)
    dummy = {"mh": np.ones((1, 1)), "ms": np.ones((1, 1))}           # predicted() takes no input from a run for this wind
    for z_s in (0.1, 2.0):
        mh = hm[:, int(np.argmin(np.abs(z - z_s)))]
        M = np.array([np.median(mh[m0 == m]) for m in masses])
        lo, hi = (10.5, 11.5) if z_s < 1 else (10.0, 11.0)
        print(f"\nz = {z_s:g}, slope over 10^{lo} - 10^{hi} Msun")
        for eps in (0.1, 0.3, 1.0):
            case = T.Case("energy", {"sn.wind_model": "energy", "sn.eps_fb": eps})
            print(f"  predicted, energy-driven, coupling {eps:g}: {predicted(case, dummy, 0, z_s, lo, hi):.2f}")
        for source in ("shell_coupled", "shell_reservoir", "shell_heating"):
            saved = np.load(OUT / f"{source}.npz")
            for key in saved.files:
                if not key.startswith(f"stars_z{z_s:g}_") or "no feedback" in key or "no stellar" in key or "own feedback" in key:
                    continue
                stars = np.array([np.median(saved[key][m0 == m]) for m in masses])
                print(f"  {slope(M, stars, lo, hi):5.2f}  {source}: {key.split('_', 2)[2]}")


if __name__ == "__main__":
    bubble() if "bubble" in sys.argv[1:] else main()
