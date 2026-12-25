"""
A star-forming disc inside a reservoir of halo gas, with stellar mass return and the persistent bubble (internal pressure).

    python -m studies.feedback.reservoir

    inflow      accreted gas joins the reservoir and reaches the disc on  "cooling": max(t_cool, t_ff), or "free fall": t_ff,
                of the reservoir gas spread uniformly inside R_vir at the virial temperature
    shell       sweeps disc and reservoir gas together, spread as f_g = M / M_h as before. When a bubble first passes the
                disc's half-mass radius the disc gas joins the reservoir; when it passes R_vir both are removed for good
    return      sf.return_fraction of the mass formed goes straight back to the disc; the supernova energy is that of all the
                mass formed
    star formation  "default": the model's halo free-fall law; "molecular": the disc molecular-gas law

"no reservoir" cases are accumulate.py with the return switched on. Writes OUT/shell_reservoir.npz and .png.
"""
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.components.chemistry import igm_metallicity
from ashvini.components.disc import scale_length_kpc
from ashvini.constants import Gyr_s, Msun_g, Z_SUN
from ashvini.cosmology import PLANCK18
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.cooling import cooled_mass, hot_gas_cooling_time
from ashvini.processes.free_fall import free_fall_time
from ashvini.processes.halo_structure import virial_radius_velocity
from ashvini.processes.imf import sn_per_msun

from .accumulate import GYR, advance
from .common import OUT, moster
from .coupled import N_EACH, NoWind, slope
from .shell import KPC, T_FB, Shell

RETURN = 0.44
HALF_MASS = 1.678       # half-mass radius of an exponential disc in scale lengths
# (star formation law, inflow rate or None for no reservoir, shell)
CASES = [(law, rate, shell) for law in ("default", "molecular") for rate, shell in
         ((None, True), ("cooling", False), ("cooling", True), ("free fall", False), ("free fall", True))]


def label(case):
    law, rate, shell = case
    return f"{law} law, {'no reservoir' if rate is None else rate}, {'bubble' if shell else 'no feedback'}"


class Reservoir(Process):
    """After "supply": infall joins the reservoir, and what reaches the disc in this step becomes the supply."""
    name = "reservoir"

    def __init__(self, n_halos, rate, Z_infall):
        self.rate, self.Z_infall = rate, Z_infall
        self.gas, self.metals = np.zeros(n_halos), np.zeros(n_halos)     # metals: those above the infall metallicity
        self.arriving_metals = np.zeros(n_halos)

    def __call__(self, f):
        self.gas += f.supply_rate * f.dt
        ok = (f.halo_mass > 0) & (self.gas > 0)
        M_h = np.where(f.halo_mass > 0, f.halo_mass, 1.0) * Msun_g
        R, V = virial_radius_velocity(M_h, f.z, PLANCK18)
        t = free_fall_time(M_h, R)
        if self.rate == "cooling":
            Z = (self.Z_infall + np.where(ok, self.metals / np.where(ok, self.gas, 1.0), 0.0)) / Z_SUN
            t = np.maximum(t, hot_gas_cooling_time(self.gas * Msun_g, R, V, Z_rel=Z))
        arrived = np.where(ok, cooled_mass(self.gas, t / Gyr_s, f.dt), 0.0)
        arrived = self.hold(arrived, ok, M_h, V, f)
        self.arriving_metals = np.where(ok, self.metals * arrived / np.where(ok, self.gas, 1.0), 0.0)
        self.gas -= arrived
        self.metals -= self.arriving_metals
        f.supply_rate = arrived / f.dt

    def hold(self, arrived, ok, M_h, V, f):
        """What of the arriving gas is kept back; nothing here (heating.py)."""
        return arrived


class ArrivingMetals(Process):
    """After "dust": the chemistry gives the supply the infall metallicity; this adds what the reservoir carried on top."""
    name = "arriving_metals"

    def __init__(self, reservoir):
        self.reservoir = reservoir

    def __call__(self, f):
        f.gas_metals_new = f.gas_metals_new + self.reservoir.arriving_metals


class Bubble(Process):
    name = "bubble"

    def __init__(self, cfg, n_halos, reservoir):
        self.cfg, self.nu_SN, self.reservoir = cfg, sn_per_msun(cfg.sn), reservoir
        self.bubbles, self.lifted = [None] * n_halos, np.zeros(n_halos, dtype=bool)
        self.cosmic_time = None
        self.ejections = 0

    def __call__(self, f):
        dt = (self.cosmic_time[f.j] - self.cosmic_time[f.j - 1]) * GYR
        formed = np.broadcast_to(f.stars_formed, f.gas_new.shape) / (1.0 - self.cfg.sf.return_fraction)
        halo = self.reservoir.gas if self.reservoir is not None else np.zeros(len(self.bubbles))
        R_disc = HALF_MASS * scale_length_kpc(f.halo_mass, f.z, self.cfg) * KPC
        out_of, lift = np.zeros(len(self.bubbles), dtype=bool), np.zeros(len(self.bubbles), dtype=bool)
        for i in range(len(self.bubbles)):
            total, M_h = f.gas_new[i] + halo[i], f.halo_mass[i]
            if not (total > 0 and M_h > 0):
                self.bubbles[i] = None
            elif self.bubbles[i] is not None or formed[i] > 0:
                shell = Shell(f.z, np.log10(M_h), total / M_h, max(formed[i], 0.0) * T_FB / dt, self.nu_SN)
                Z = f.gas_metals_new[i] / f.gas_new[i] / Z_SUN if f.gas_new[i] > 0 else self.reservoir.Z_infall / Z_SUN
                bubble = advance(shell, self.bubbles[i], dt, Z, True)
                if bubble is not None and bubble[0] >= shell.R_vir:
                    out_of[i], bubble = True, None
                    self.ejections += 1
                elif bubble is not None and self.reservoir is not None and not self.lifted[i] and bubble[0] > R_disc[i]:
                    lift[i] = self.lifted[i] = True
                self.bubbles[i] = bubble
            if self.bubbles[i] is None:
                self.lifted[i] = False
        if self.reservoir is not None:
            r = self.reservoir
            r.gas = np.where(out_of, 0.0, r.gas + np.where(lift, f.gas_new, 0.0))
            # reservoir metals are counted above the infall metallicity
            extra = np.maximum(f.gas_metals_new - r.Z_infall * f.gas_new, 0.0)
            r.metals = np.where(out_of, 0.0, r.metals + np.where(lift, extra, 0.0))
        gone = out_of | lift
        f.gas_new = np.where(gone, 0.0, f.gas_new)
        f.gas_metals_new = np.where(gone, 0.0, f.gas_metals_new)
        f.dust_new = np.where(gone, 0.0, f.dust_new)


def run(case, reservoir_class=Reservoir, bubble_class=Bubble, wind=False, extra=None):
    warnings.filterwarnings("ignore")
    law, rate, with_shell = case
    settings = {"reion.form": "equilibrium", "sf.return_fraction": RETURN}
    if law == "molecular":
        settings.update({"disc.enabled": True, "disc.star_formation_law": "molecular"})
    cfg = config.override(**{**settings, **(extra or {})})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z = d["hm"][pick], d["z"]
    t = utils.time_at_z(z)
    reservoir = None if rate is None else reservoir_class(len(hm), rate, igm_metallicity(cfg))
    bubble = bubble_class(cfg, len(hm), reservoir) if with_shell else None
    if bubble is not None:
        bubble.cosmic_time = t

    def edit(chain):
        if not wind:        # wind=True keeps the model's own mass-loaded wind
            chain.replace("feedback", NoWind())
        if reservoir is not None:
            chain.insert_after("supply", reservoir).insert_after("dust", ArrivingMetals(reservoir))
        if bubble is not None:
            chain.insert_after("floors", bubble)

    integrator = GridIntegrator(cfg)
    integrator.edit_chain = edit
    # the reservoir's gas at each step, recorded after the whole chain
    held = np.zeros((len(hm), len(z)))

    if reservoir is not None:
        class Record(Process):
            name = "record_reservoir"

            def __call__(self, f):
                held[:, f.j] = reservoir.gas

        def edit_and_record(chain):
            edit(chain)
            chain.insert_after("bubble" if bubble is not None else "floors", Record())

        integrator.edit_chain = edit_and_record
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    ejections = 0 if bubble is None else bubble.ejections
    print(f"done: {label(case)}; {ejections} ejections", flush=True)
    return {"m0": d["m0"][pick], "hm": hm, "z": z, "stars": state.stars_mass, "gas": state.gas_mass, "held": held}


def main():
    with Pool(len(CASES)) as pool:
        results = pool.map(run, CASES, chunksize=1)
    hm, z, m0 = results[0]["hm"], results[0]["z"], results[0]["m0"]
    masses = np.unique(m0)
    saved = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex="col", sharey="col")
    colours = {None: "C3", "cooling": "C0", "free fall": "C1"}
    for col, z_s in enumerate((0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda x: np.array([np.median(x[m0 == m]) for m in masses])
        target = moster(M, z_s)
        print(f"\nz = {z_s}:  slope {lo:.1f}-{hi:.1f}   slope all   log M*/M_h at each final mass")
        print(f"  {'Moster et al. (2018)':46s} {slope(M, target, lo, hi):6.2f}  {slope(M, target, 0, 20):6.2f}  {np.round(np.log10(target / M), 2)}")
        for row, law in enumerate(("default", "molecular")):
            axes[row, col].loglog(M, target, "k", lw=2, label="Moster et al. (2018)")
            axes[row, col].set_title(f"{law} law, z = {z_s:g}", fontsize=10)
        for case, r in zip(CASES, results):
            law, rate, with_shell = case
            stars = median(r["stars"][:, j])
            saved[f"stars_z{z_s:g}_{label(case)}"] = r["stars"][:, j]
            with np.errstate(divide="ignore"):
                print(f"  {label(case):46s} {slope(M, stars, lo, hi):6.2f}  {slope(M, stars, 0, 20):6.2f}  {np.round(np.log10(stars / M), 2)}")
                axes[("default", "molecular").index(law), col].loglog(
                    M, stars, "-" if with_shell else ":", color=colours[rate], marker=".",
                    label=label(case).split(" law, ")[1])
        print("    disc gas / M*, reservoir gas / M_h  (bubble cases)")
        for case, r in zip(CASES, results):
            if case[2]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = median(r["gas"][:, j]) / median(r["stars"][:, j])
                print(f"    {label(case):46s} {np.round(ratio, 1)}   {np.round(median(r['held'][:, j]) / M, 4)}")
    for row in (0, 1):
        axes[row, 0].set_ylabel(r"M$_*$ [M$_\odot$]")
        axes[1, row].set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[1, 2].set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_reservoir.png", dpi=150)
    np.savez(OUT / "shell_reservoir.npz", **saved)
    print(f"\nsaved {OUT / 'shell_reservoir.png'}")


if __name__ == "__main__":
    main()
