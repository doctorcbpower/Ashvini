"""
What changes the gas histories on the papers' trees: the supernova delay, evaporation after reionisation, and the time over
which merger growth is delivered.

    python -m studies.gas_supply.trials delay uv smoothing

Halos of 1e7 Msun for delay and uv, 1e8 and 1e9 for smoothing. Needs data/inputs/merger_trees.h5.
"""
import argparse
import json
import warnings

import numpy as np

from ashvini import config
from papers import published
from papers.menon2024.run import SPEC

REIONISATION = 7.0


class Evaporate:
    """A trial process: after reionisation the gas already present is lost on the time tau (Gyr)."""
    name = "evaporate"

    def __init__(self, tau):
        self.tau = tau

    def __call__(self, frame):
        if frame.z < REIONISATION:
            frame.gas_new = frame.gas_new * np.exp(-frame.dt / self.tau)


def run(mass, *, step_count_delay=False, evaporate=None, **overrides):
    """(state, trees) of one mass bin with the present model."""
    trees = published.Trees()
    halo, rate = trees(mass, "present")
    cfg = config.override(**{**json.loads(SPEC.read_text())["inputs"]["base_overrides"], **overrides})
    it = published.integrator(cfg, "present")
    if step_count_delay:
        it.delay_factory = lambda t: published.StepCountDelay(cfg, t)
    if evaporate:
        it.edit_chain = lambda chain: chain.insert_after("gas_and_stars", Evaporate(evaporate))
    state, _ = it.run(halo, rate, trees.redshift)
    return state, trees


def delay():
    """Times each halo is emptied of gas before reionisation, and the final stellar mass, against the delay."""
    cases = [(f"{ms} Myr", {"sn.delay_time": ms / 1e3}) for ms in (15, 30, 50, 100, 200)]
    cases.append(("15 Myr as a number of steps (the papers)", {"step_count_delay": True}))
    for label, kw in cases:
        state, trees = run(1e7, **{"sn.type": "delayed", **kw})
        early = (trees.time > 0.14) & (trees.redshift > REIONISATION)
        empty = state.gas_mass[:, early] <= 0
        episodes = (empty[:, 1:] & ~empty[:, :-1]).sum(1)
        print(f"{label:42s} emptied {np.median(episodes):.0f} times before z = 7; final stars {np.median(state.stars_mass[:, -1]):.2g}",
              flush=True)


def uv():
    """Median gas mass at 0.8 and 1 Gyr, with and without evaporation of the gas present."""
    for label, tau in (("as the model is", None), ("evaporate, 100 Myr", 0.1), ("evaporate, 30 Myr", 0.03), ("evaporate, 10 Myr", 0.01)):
        for feedback in ("instantaneous", "delayed"):
            state, trees = run(1e7, evaporate=tau, **{"sn.type": feedback})
            a, b = (np.median(state.gas_mass[:, np.argmin(abs(trees.time - t))]) for t in (0.8, 1.0))
            fold = 200.0 / np.log(a / b) if b > 0 and a > b else np.nan
            print(f"{label:20s} {feedback:13s} gas at 0.8, 1.0 Gyr: {a:.3g} {b:.3g}; e-folding {fold:.0f} Myr", flush=True)


def smoothing():
    """Final stellar mass against the number of dynamical times over which merger growth is delivered (accretion.smoothing_t_dyn)."""
    for mass in (1e8, 1e9):
        reference = None
        for n in (0.0, 0.1, 0.5, 1.0):
            state, _ = run(mass, **{"sn.type": "delayed", "accretion.smoothing_t_dyn": n})
            stars = np.median(state.stars_mass[:, -1])
            reference = stars if reference is None else reference
            print(f"{mass:.0e} smoothing {n:3.1f} t_dyn: final stars {stars:.3g} ({stars / reference:.2f} of unsmoothed)", flush=True)


def main(argv=None):
    every = {"delay": delay, "uv": uv, "smoothing": smoothing}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", nargs="+", choices=list(every))
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    for name in args.study:
        print(f"== {name}", flush=True)
        every[name]()


if __name__ == "__main__":
    main()
