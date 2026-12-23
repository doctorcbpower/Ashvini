"""Paths, inputs and small helpers shared by the comparison scripts."""
import numpy as np

from ashvini import utils
from papers.kravtsov2022 import run as R

OUT = R.OUT / "grumpy"                                  # GRUMPY's results and the comparison figures
N_HALOES, N_STEPS = 800, 1500                           # as papers.kravtsov2022.run
VARIANT_NAMES = ["fiducial", "zrei9", "noUV", "etap0.4", "etap0", "norm1.8", "norm7.2", "preventive"]


def trees():
    """The trees papers.kravtsov2022.run made."""
    path = R.OUT / f"trees_{N_HALOES}.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run `python -m papers.kravtsov2022.run` first")
    return np.load(path)


def sizes_offsets():
    """The log10 disc size offset of each halo, as papers.kravtsov2022.run draws them."""
    return np.random.default_rng(2).normal(0.0, R.SCATTER_DEX, N_HALOES)


def inputs():
    """What GRUMPY is given: the tree nodes (t in Gyr, halo mass), a fine t(z) table and the size offsets."""
    tree = trees()
    t = utils.time_at_z(tree["z"])
    tfine = np.linspace(t[0], t[-1], 4000)
    zfine = utils.z_at_time(tfine)
    zfine[0], zfine[-1] = tree["z"][0], tree["z"][-1]
    return {"t": t, "mass": tree["mass"], "tfine": tfine, "zfine": zfine, "size": sizes_offsets()}


def grumpy(name="fiducial"):
    """GRUMPY's result for a variant: y[halo, (Mh, Mg, M*, MZg, MZ*), step] and t[halo, step]."""
    path = OUT / f"{name}.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run `python -m papers.kravtsov2022.grumpy_comparison.run_grumpy` first")
    return np.load(path)


def ashvini(name="fiducial"):
    return np.load(R.OUT / f"{name}.npz")


def moster(mass):
    """Moster, Naab & White (2018) stellar mass at z = 0.1."""
    x = mass / 10 ** 11.80
    return mass * 0.156 * 2 * 0.14 / (x ** -1.75 + x ** 0.57)
