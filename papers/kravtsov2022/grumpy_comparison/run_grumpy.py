"""
Run GRUMPY's own integrate_single on Ashvini's trees with the parameters of Table 1 of the paper.

    GRUMPY_DIR=/path/to/GRUMPY python -m papers.kravtsov2022.grumpy_comparison.run_grumpy [variant ...]

GRUMPY (github.com/virajvman/GRUMPY, tested at commit a8936dd) has no licence: none of its code is in this repository, and it is
imported from your own copy. Its track preparation (mah_fitting.single_tmdlmdlt) and integrator are called as they are.
"""
import importlib.util
import os
import sys
import types
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import UnivariateSpline

from .common import OUT, inputs

H0, OM, OB = 67.66, 0.30966, 0.04897                    # the cosmology of the Ashvini run
h = H0 / 100
COSMO = dict(H0=H0, H0iGyr=H0 / 9.77814e2, h23i=h ** (-2 / 3) / 1.687, Ob0=OB, Om0=OM, OmL=1 - OM, fbuni=OB / OM)
BASE = dict(tausf=2.5, eta_power=-0.35, eta_norm=3.6, eta_mass=1e10, eta_c=4.5, Rloss1=0.56, Zsun=0.015, Z_IGM=1e-3 * 0.015,
            SigHIth=0.2, epsin_pr=1.0, zwind=1.0, zrei=6.0, rei_model="okamoto", gamma=15.0, h2_model="gd14", rpert_sig=0.25, yZ=0.06,
            mstar_ini=10.0)
VARIANTS = {"fiducial": {}, "zrei9": {"zrei": 9.0}, "noUV": {"rei_model": "noreion"}, "etap0.4": {"eta_power": -0.4},
            "etap0": {"eta_power": 0.0}, "norm1.8": {"eta_norm": 1.8, "eta_power": -0.4}, "norm7.2": {"eta_norm": 7.2, "eta_power": -0.4},
            "preventive": {"eta_norm": 2.7, "epsin_pr": 0.6, "zwind": 1.35}}

_state = {}


def load_grumpy():
    """(galaxy_model, mah_fitting) from $GRUMPY_DIR."""
    where = os.environ.get("GRUMPY_DIR")
    if not where or not os.path.isdir(os.path.join(where, "scripts")):
        raise SystemExit("set GRUMPY_DIR to your clone of github.com/virajvman/GRUMPY")
    # tqdm and pandas are imported by GRUMPY but not used by the functions called here
    for name, attrs in (("tqdm", {"tqdm": lambda x, **k: x}), ("pandas", {})):
        if importlib.util.find_spec(name) is None and name not in sys.modules:
            module = types.ModuleType(name)
            module.__dict__.update(attrs)
            sys.modules[name] = module
    sys.path.append(os.path.join(where, "scripts"))
    import galaxy_model
    import mah_fitting
    return galaxy_model, mah_fitting


def setup():
    """Per process: GRUMPY's modules, the inputs and z(t)."""
    if not _state:
        gm, mah = load_grumpy()
        d = inputs()
        _state.update(gm=gm, mah=mah, d=d, zspl=UnivariateSpline(d["tfine"], d["zfine"], s=0))
    return _state


def one(job):
    i, variant = job
    warnings.filterwarnings("ignore")
    s = setup()
    gm, d, zspl = s["gm"], s["d"], s["zspl"]
    p = {**BASE, **VARIANTS[variant]}
    p["beta"] = gm.get_beta(p["zrei"], p["gamma"])
    ok = d["mass"][i] > 0
    t, m = d["t"][ok], d["mass"][i][ok]
    _, _, t0, m0, slope, _ = s["mah"].single_tmdlmdlt(dict(i=i, mah_names=str(i), tstart_max=np.inf, mpeak_min=0.0, times=t,
                                                          aexp=1 / (1 + zspl(t)), m200c=m))
    tout = t[1:]
    gm.gevol_func.sfr = 0.0
    info = dict(t0=t0, m0=m0, mstar_ini=p["mstar_ini"], astart=1 / (1 + float(zspl(t0))), tout=tout, model_params=p, cosmo=COSMO,
                zspl=zspl, dlmdltspl=slope, rpd=np.array([d["size"][i]]))
    y = gm.integrate_single(info)
    return i, y[:5].astype(float), np.linspace(tout[0], tout[-1], 1000)


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(setup()["d"]["mass"])
    with ProcessPoolExecutor(max_workers=8) as pool:
        for variant in names or VARIANTS:
            out = list(pool.map(one, [(i, variant) for i in range(n)], chunksize=4))
            y, t = np.full((n, 5, 1000), np.nan), np.zeros((n, 1000))
            for i, yi, ti in out:
                y[i, :, :yi.shape[1]], t[i] = yi, ti
            np.savez(OUT / f"{variant}.npz", y=y, t=t)
            print(variant, "done; failed integrations:", sum(yi.shape[1] != 1000 for _, yi, _ in out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
