"""
Occupation against peak mass for the satellites of a DORCHA host, each with its own history and infall time, beside the Milky
Way satellite constraint of Nadler et al. (2020).

    python -m studies.feedback.dorcha [CPUS]

The model is studies.feedback.baseline's (individual supernovae). Each satellite's bound mass is followed up to its infall on
to the host (orbit file from analysistools.orbits), held at the running maximum, and frozen afterwards, so no more gas is
accreted. There is no stripping of gas or stars and no host radiation. "lw" replaces the fixed H2 gate by the mean
Lyman-Werner background of lw.py. Data: $DORCHA_DIR (default ~/Currentwork/Dorcha). Writes OUT/dorcha/*.npz and scores.csv.

Limits: the histories start at the tree's resolution (about 8e6 Msun), so smaller progenitors are not followed; satellites
with peak mass above 1e10 Msun, and those with no recorded infall, are left out. Counts (n_bright: M_V < 0; n_MVm8:
M_V < -8) are for this host, of mass HOST_M200, with no disruption by a central disc.
"""
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from ashvini import config
from ashvini.integrators.events import EventIntegrator
from papers.kravtsov2022.figures import magnitude

from . import lw
from .baseline import SETTINGS
from .common import OUT
from .satellites import NADLER, occupation

DATA = Path(os.environ.get("DORCHA_DIR", "~/Currentwork/Dorcha")).expanduser()
ROOT = OUT / "dorcha"
HOST_M200 = 2.3e12                      # Msun at z = 0 (Group_M_Crit200 of host 0), about twice the Milky Way
M_MAX = 1.0e10
# name: (z_reion, gate)
VARIANTS = {"z6": (6.0, "fixed"), "z7": (7.0, "fixed"), "z8": (8.0, "fixed"), "z7_lw": (7.0, "lw")}


def histories():
    """(z, hm[n_sat, n_snap], peak, z_infall, survives) from the orbit file and the snapshot redshifts."""
    with h5py.File(DATA / "trees.hdf5") as f:
        z = f["TreeTimes/Redshift"][:]
    with h5py.File(DATA / "orbits_host0_test.h5") as f:
        g, offset = f["Satellites"], f["Series/offset"][:]
        snap, mass = f["Series/snapnum"][:], f["Series/mass"][:]
        t = f["Series/t"][:]
        t_inf, z_inf, last = g["t_infall"][:], g["z_infall"][:], g["last_resolved_snap"][:]
        inside = g["inside_now"][:]
    hm, z_in, survives = [], [], []
    for i in np.flatnonzero(np.isfinite(t_inf)):
        s = slice(offset[i], offset[i + 1])
        before = (t[s] <= t_inf[i]) & np.isfinite(mass[s])
        if not before.any():
            continue
        h = np.zeros(len(z))
        h[snap[s][before]] = mass[s][before]
        h = np.maximum.accumulate(h)          # fills snapshot gaps and holds the peak after infall
        if h[-1] <= M_MAX:
            hm.append(h)
            z_in.append(z_inf[i])
            survives.append(bool(inside[i]) and last[i] == len(z) - 1)
    hm = np.array(hm)
    return z, hm, hm[:, -1], np.array(z_in), np.array(survives)


_DATA = None


def run_one(args):
    global _DATA
    warnings.filterwarnings("ignore")
    variant, i = args
    if _DATA is None:
        _DATA = histories()
    z, hm = _DATA[0], _DATA[1]
    z_reion, gate = VARIANTS[variant]
    cfg = config.override(**{**SETTINGS, "reion.z_reion": z_reion, "events.reionised_below_z": z_reion})
    it = EventIntegrator(cfg, sampler="stochastic", seed=[11, i])
    if gate == "lw":
        can_form = lw.gate(z_reion, 0.0)
        it.can_form_stars = can_form
    state, _ = it.run(hm[i:i + 1], np.zeros((1, len(z))), z)
    return state.stars_mass[0, -1]


def main():
    cpus = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ROOT.mkdir(parents=True, exist_ok=True)
    z, hm, peak, z_inf, survives = histories()
    print(f"{len(peak)} satellites ({survives.sum()} still inside the host); median peak mass {np.median(peak):.2e}, "
          f"median infall redshift {np.median(z_inf):.2f}", flush=True)
    with ProcessPoolExecutor(cpus) as pool:
        for variant in VARIANTS:
            path = ROOT / f"{variant}.npz"
            if not path.is_file():
                mstar = np.array(list(pool.map(run_one, [(variant, i) for i in range(len(peak))], chunksize=4)))
                np.savez(path, mstar=mstar, peak=peak, z_infall=z_inf, survives=survives)
            print(f"done {variant}", flush=True)

    rows = []
    print(f"\npeak mass at which half the satellites have M_V < 0 (Nadler et al.: below {NADLER:.1e}); fraction at that mass")
    for variant in VARIANTS:
        mstar = np.load(ROOT / f"{variant}.npz")["mstar"]
        bright = (np.nan_to_num(magnitude(mstar), nan=8.0) < 0).astype(float)
        for sample, keep in (("all", np.ones(len(peak), bool)), ("surviving", survives)):
            half, frac = occupation(peak[keep], bright[keep], 0.5)
            half_any, _ = occupation(peak[keep], mstar[keep], 1.0)
            rows.append({"variant": variant, "sample": sample, "n": int(keep.sum()), "log_half_MV0": round(float(half), 3),
                         "frac_at_nadler": round(float(frac), 3), "log_half_1Msun": round(float(half_any), 3),
                         "n_bright": int(bright[keep].sum()),
                         "n_MVm8": int((np.nan_to_num(magnitude(mstar), nan=8.0)[keep] < -8).sum())})
            print(rows[-1])
    with open(ROOT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
