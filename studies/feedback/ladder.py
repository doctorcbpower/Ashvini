"""
A simple model built up one process at a time, compared with Moster et al. (2018) at z = 0 and 2, on trees to 10^14 Msun.

    python -m studies.feedback.ladder <set> [...]      # ladder, uv, winds, reservoir, isolate

Cases A-L, the hot reservoir with a spread in spin, and the isolation of each process (including 1, 2 and 3 gas zones).
Each set writes OUT/simple_<set>.npz (stellar mass at z = 0 and 2) and prints M*/Moster. Nothing here was tuned.
"""
import argparse
import json
import warnings

import numpy as np

from ashvini import config
from ashvini.components.disc import SchmidtKennicuttStarFormation
from ashvini.components.gas_cycle import GasReturn, HotReservoir, OuterDisc
from ashvini.components.inflow import CosmicInflow
from ashvini.fiducial_parameters import FIDUCIAL
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import reionization as uv
from papers.menon2024.run import SPEC

from .common import OUT, forest, median_in_bin, moster, utils

WIDE = (1e9, 1e10, 1e11, 1e12, 1e13, 1e14)
NARROW = (1e10, 3e10, 1e11, 3e11, 6e11, 1e12)
TREES = {"ladder": ("wide_40", WIDE, 40, 0.00025, 1), "uv": ("wide_40", WIDE, 40, 0.00025, 1), "winds": ("wide_40", WIDE, 40, 0.00025, 1),
         "reservoir": ("narrow_80", NARROW, 80, 0.00025, 2), "isolate": ("narrow_40", NARROW, 40, 0.001, 4)}

# named groups of overrides
OVER = {"disc": {"disc.enabled": True, "disc.star_formation_law": "schmidt_kennicutt"},
        "bh": {**{f"bh.seeding.{c}.enabled": True for c in ("pop3", "direct_collapse", "halo_mass_threshold")},
               "bh.eddington_multiplier": 9.0, "bh.wind_model": "msigma_energy"},
        "cut": {"accretion.hot_mass_Msun": FIDUCIAL.M_hot, "accretion.hot_sharpness": FIDUCIAL.phi_coldhot},
        "strong": {"sn.pi_fid": 3.0}, "steep": {"sn.mass_slope": 2 / 3}, "nouv": {"reion.UVB_enabled": False},
        "inner": {"disc.angular_momentum_ratio": 0.5}}


def _uv_fraction(halo_mass, z, boost):
    """Baryon fraction for haloes (N, n) on redshifts (n,) below 10."""
    g = config.DEFAULT.reion
    return uv.s(np.maximum(halo_mass, 1.0) / (boost * uv.M_c(z, g.z_reion, g.gamma)), g.omega)


class MoreUVInflow(CosmicInflow):
    """CosmicInflow with the UV characteristic mass multiplied by boost: a stress test."""
    def __init__(self, cfg, boost):
        super().__init__(cfg)
        self.boost = boost

    def rate(self, redshift, halo_mass, halo_mass_rate):
        out = super().rate(redshift, halo_mass, halo_mass_rate)
        z = np.asarray(redshift)[0]
        late = z <= 10
        boosted = _uv_fraction(halo_mass[:, late], z[late], self.boost)
        plain = _uv_fraction(halo_mass[:, late], z[late], 1.0)
        out[:, late] *= boosted / np.maximum(plain, 1e-300)
        return out


class SpinSpreadStarFormation(SchmidtKennicuttStarFormation):
    """Each halo has its own spin, constant in time: R_d is proportional to it, so the rate goes as spin^(2 - 2 N)."""
    def __init__(self, cfg, spin):
        super().__init__(cfg)
        self.factor = (spin / cfg.disc.spin_parameter) ** (2.0 - 2.0 * cfg.disc.schmidt_kennicutt_slope)

    def halo_rate_coefficient(self, redshift, halo_mass, gas_mass):
        return super().halo_rate_coefficient(redshift, halo_mass, gas_mass) * self.factor


def case(groups=(), returns=None, hot=False, outer=None, uv_boost=1.0, spread=False):
    """returns: keyword arguments of GasReturn, or None; outer: n_dyn of the outer disc, or None."""
    return dict(groups=list(groups), returns=returns, hot=hot, outer=outer, uv_boost=uv_boost, spread=spread)


def sets():
    stars_and_wind = dict(reincorporation="dynamical")
    slow = dict(reincorporation="halo_mass")
    base, full = ["disc", "cut"], ["disc", "cut", "bh"]
    out = {"ladder": {"A": case(), "B": case(["disc"]), "C": case(base), "D": case(base, stars_and_wind), "E": case(full, stars_and_wind),
                      "F": case(full, slow)}}
    out["uv"] = {"G": case(full, dict(slow, uv_block=True)), "H": case(full, dict(slow, uv_block=True, uv_evaporate=True)),
                 "I": case(full, dict(slow, uv_block=True, uv_evaporate=True, uv_mass_boost=5.0), uv_boost=5.0)}
    out["winds"] = {k: case(full + extra, slow) for k, extra in (("J", ["steep"]), ("K", ["strong"]), ("L", ["steep", "strong"]))}
    hot_back = dict(slow, hot=True)
    res = {"F": case(full, slow), "L": case(full + ["steep", "strong"], slow)}
    res["FH"] = case(["disc", "bh"], hot_back, hot=True)
    res["FHS"] = case(["disc", "bh"], hot_back, hot=True, spread=True)
    res["LHS"] = case(["disc", "bh", "steep", "strong"], hot_back, hot=True, spread=True)
    out["reservoir"] = res

    # each process on its own, all together and left out in turn; then 1, 2 and 3 zones
    def make(switches, n_outer=3.0):
        stars, gas = "rstar" in switches, "rgas" in switches
        returns = dict(return_fraction=0.4 if stars else 0.0, reincorporation="halo_mass" if gas else None) if stars or gas else None
        if returns is not None and "hot" in switches:
            returns["hot"] = True
        groups = [s for s in switches if s in OVER]
        return case(groups, returns, hot="hot" in switches, outer=n_outer if "outer" in switches else None)
    everything = ["disc", "cut", "rstar", "rgas", "bh"]
    cases = {"base": make([])}
    cases.update({f"only {k}": make([k]) for k in ("disc", "cut", "hot", "rstar", "rgas", "bh", "strong", "steep", "nouv")})
    cases["full"] = make(everything)
    cases.update({f"full - {k}": make([x for x in everything if x != k]) for k in everything})
    cases.update({f"full + {k}": make(everything + [k]) for k in ("strong", "steep", "nouv")})
    for w, extra in (("F", []), ("L", ["strong", "steep"])):
        cases[f"{w} 1 zone"] = make(["disc", "rstar", "bh"] + extra)
        cases[f"{w} 2 zones"] = make(["disc", "rstar", "bh", "hot", "rgas"] + extra)
        for n in (1, 3, 10):
            cases[f"{w} 3 zones N={n}"] = make(["disc", "rstar", "bh", "hot", "rgas", "outer", "inner"] + extra, float(n))
    out["isolate"] = cases
    return out


def run(spec, trees):
    """Stellar mass at z = 0 and 2, (N, 2)."""
    hm, z, m0 = trees["hm"], trees["z"], trees["m0"]
    base = dict(json.loads(SPEC.read_text())["inputs"]["base_overrides"])
    base.update({"reion.UVB_enabled": True, "sn.type": "instantaneous"})
    for group in spec["groups"]:
        base.update(OVER[group])
    spin = 0.035 * np.exp(0.5 * np.random.default_rng(3).standard_normal(len(m0)))
    idx = [-1, int(np.argmin(abs(z - 2)))]
    stars = np.zeros((len(m0), 2))
    for mass in np.unique(m0):                            # one final mass at a time keeps the memory down
        s = m0 == mass
        n = s.sum()
        cfg = config.override(**base)
        it = GridIntegrator(cfg)
        it.inflow = MoreUVInflow(cfg, spec["uv_boost"]) if spec["uv_boost"] != 1 else CosmicInflow(cfg)
        if spec["spread"]:
            it.star_formation = SpinSpreadStarFormation(cfg, spin[s])
        hot = HotReservoir(n) if spec["hot"] else None

        def edit(chain, n=n, hot=hot):
            if hot is not None:
                chain.insert_after("supply", hot)
            if spec["outer"] is not None:
                chain.insert_after("hot_reservoir", OuterDisc(n, spec["outer"]))
            if spec["returns"] is not None:
                kw = dict(spec["returns"])
                if kw.pop("hot", False):
                    kw["hot"] = hot
                chain.insert_after("dust", GasReturn(n, **kw))

        it.edit_chain = edit
        state, _ = it.run(hm[s], utils.growth_rates(hm[s], z), z)
        stars[s] = state.stars_mass[:, idx]
        del state
    return stars


def main(argv=None):
    every = sets()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", nargs="+", choices=[*every, "all"])
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in every if "all" in args.set else args.set:
        trees = forest(*TREES[name])
        z2 = int(np.argmin(abs(trees["z"] - 2)))
        masses = np.unique(trees["m0"])
        print(f"== {name}: M*/Moster for each final halo mass " + " ".join(f"{m:.0e}" for m in masses), flush=True)
        saved = {}
        for label, spec in every[name].items():
            stars = run(spec, trees)
            saved[label] = stars
            np.savez(OUT / f"simple_{name}.npz", m0=trees["m0"], Mh0=trees["hm"][:, -1], Mh2=trees["hm"][:, z2], **saved)
            rows = []
            for k, (col, zz) in enumerate(((-1, 0.1), (z2, 2))):
                mh = trees["hm"][:, col]
                rows.append(" ".join("%.2f" % (np.median(stars[trees["m0"] == m, k]) / moster(np.median(mh[trees["m0"] == m]), 0 if zz == 0.1 else 2))
                                     for m in masses))
            print(f"{label:18s} z0: {rows[0]} | z2: {rows[1]}", flush=True)


if __name__ == "__main__":
    main()
