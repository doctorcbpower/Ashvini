"""The target relation, the trees and the measures of agreement shared by the feedback studies."""
import os
from pathlib import Path

import numpy as np

from ashvini import utils
from ashvini.paths import output_root
from ashvini.trees.foraois_adapter import build_forest_masses

OUT = Path(output_root()) / "feedback_testing"
FORAOIS_CONFIG = Path(os.environ.get("FORAOIS_CONFIG", "~/MyCodes/foraois/config/planck2018_camb.yml")).expanduser()
Z_SUN = 0.015

# Moster, Naab & White (2018), all centrals: z -> log M1, epsilon_N, beta, gamma
MOSTER = {0.1: (11.80, .14, 1.75, .57), 0.5: (11.85, .16, 1.70, .58), 1: (11.95, .18, 1.60, .60), 2: (12.00, .18, 1.55, .62),
          4: (12.05, .19, 1.50, .64), 8: (12.10, .24, 1.30, .64)}


def moster(halo_mass, z):
    """Stellar mass at halo mass and redshift, interpolated in z between the tabulated fits."""
    zs = list(MOSTER)
    m1, eps, beta, gamma = (np.interp(z, zs, [MOSTER[k][i] for k in zs]) for i in range(4))
    x = np.asarray(halo_mass) / 10 ** m1
    return np.asarray(halo_mass) * 0.156 * 2 * eps / (x ** -beta + x ** gamma)


def forest(name, masses, n_each, dz, seed):
    """n_each main-progenitor histories per final mass, to z = 0, cached in OUT/trees/name.npz: dict(hm, z, m0)."""
    path = OUT / "trees" / f"{name}.npz"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        m0 = np.repeat(np.asarray(masses, dtype=float), n_each)
        hm, _, z, _ = build_forest_masses(str(FORAOIS_CONFIG), m0, 0.0, 20.0, dz, m_res_fraction=1e-4, seed=seed, algorithm="zh",
                                          backend="numba")
        np.savez(path, hm=hm, z=z, m0=m0)
    d = np.load(path)
    return {k: d[k] for k in ("hm", "z", "m0")}


def median_in_bin(halo_mass, value, log_mass, half_width=0.2, minimum=15):
    """Median of value over haloes within half_width dex of 10^log_mass; nan with fewer than minimum."""
    k = np.abs(np.log10(np.maximum(halo_mass, 1.0)) - log_mass) < half_width
    return np.median(value[k]) if k.sum() >= minimum else np.nan

