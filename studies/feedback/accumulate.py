"""
coupled.py with one bubble per halo that successive star formation keeps feeding, in place of independent episodes.

    python -m studies.feedback.accumulate        (after studies.feedback.coupled, whose results it compares against)

Each halo carries the shell radius R, its momentum p = A R v and the interior energy E from step to step. The stars formed
in a step set L and pdot; A = 2 f_g sigma^2 / G and F_g are those of the halo and gas at that step (p and E carry over). The
cooling rule is spread.py's, tested at the start of each step with the age of the bubble:

    no internal pressure    radiative: dp/dt = pdot - F_g and E = 0.  Hot: dp/dt = 2E/R - F_g, dE/dt = L - 2Ev/R + A v^3 / 2
    internal pressure       the same hot equations; radiative only drops the A v^3 / 2 term (the interior never radiates)

The shell passing R_vir removes all the gas, which does not return, and ends the bubble. A shell that falls back to 5 per
cent of its radius at the start of a step also ends it. Writes OUT/shell_accumulate.npz and .png.
"""
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from ashvini import config, utils
from ashvini.constants import Z_SUN
from ashvini.integrators.chain import Process
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.imf import sn_per_msun

from .common import OUT, moster
from .coupled import N_EACH, NoWind, slope
from .shell import KPC, MYR, T_FB, Shell
from .spread import radiative

GYR = 1000 * MYR
R_MIN = KPC / 1000      # a bubble smaller than 1 pc is treated as none: the equations become too stiff to integrate


def advance(shell, bubble, dt, Z_rel, pressure):
    """
    The bubble (R, p, E, age) after dt, with shell.L and shell.pdot acting; None if there is none (it has fallen back, or
    none could start). bubble None starts one, at the constant velocity of the unchanging solution.
    """
    A, F, L, pdot = shell.A, shell.F_g, shell.L, shell.pdot
    if bubble is None:
        if L <= 0:
            return None
        # a new bubble is radiative: t_cool grows as age^2
        v = shell.start_velocity("energy", k=0) if pressure else shell.start_velocity("momentum")
        R = v * dt
        if R < R_MIN:
            return None
        return R, A * R * v, 0.5 * R * (A * v ** 2 + F) if pressure else 0.0, dt

    R0, p0, E0, age = bubble
    if R0 < R_MIN:
        return None
    hot = not radiative(shell, age, R0, p0 / (A * R0), Z_rel)
    E0 = E0 if (hot or pressure) else 0.0
    scale = np.array([R0, max(abs(p0), A * R0 * R0 / dt), max(E0, L * dt, A * R0 * (R0 / dt) ** 2)])

    def rhs(t, y):
        R, p, E = y * scale
        v = p / (A * R)
        if not (hot or pressure):
            return np.array([v, pdot - F, 0.0]) / scale
        drive = 2 * E / R
        heat = L - drive * v + (0.5 * A * v ** 3 if hot else 0.0)
        return np.array([v, drive - F, heat]) / scale

    def fallen(t, y):
        return y[0] - max(0.05, 0.5 * R_MIN / R0)
    fallen.terminal, fallen.direction = True, -1

    sol = solve_ivp(rhs, (0.0, dt), np.array([R0, p0, E0]) / scale, method="LSODA", events=fallen, rtol=1e-6, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    if sol.status == 1:
        return None
    R, p, E = sol.y[:, -1] * scale
    return R, p, E, age + dt


class AccumulatingShell(Process):
    name = "shell_ejection"

    def __init__(self, nu_SN, n_halos, pressure):
        self.nu_SN, self.pressure = nu_SN, pressure
        self.bubbles = [None] * n_halos
        self.cosmic_time = None          # set by the caller
        self.ejections = []              # (halo, z)

    def on_eject(self, i, j, shell, bubble):
        """Called with the bubble (R, p, E, age) that has just passed R_vir, for studies that follow it further."""

    def __call__(self, f):
        dt = (self.cosmic_time[f.j] - self.cosmic_time[f.j - 1]) * GYR
        stars = np.broadcast_to(f.stars_formed, f.gas_new.shape)
        out_of = np.zeros(len(self.bubbles), dtype=bool)
        for i in range(len(self.bubbles)):
            gas, M_h = f.gas_new[i], f.halo_mass[i]
            if not (gas > 0 and M_h > 0):
                self.bubbles[i] = None
                continue
            if self.bubbles[i] is None and not stars[i] > 0:
                continue
            # Shell takes a stellar mass injected over T_FB: scale the step's stars to give their rate
            shell = Shell(f.z, np.log10(M_h), gas / M_h, max(stars[i], 0.0) * T_FB / dt, self.nu_SN)
            bubble = advance(shell, self.bubbles[i], dt, f.gas_metals_new[i] / gas / Z_SUN, self.pressure)
            if bubble is not None and bubble[0] >= shell.R_vir:
                self.on_eject(i, f.j, shell, bubble)
                out_of[i], bubble = True, None
                self.ejections.append((i, f.z))
            self.bubbles[i] = bubble
        f.gas_new = np.where(out_of, 0.0, f.gas_new)
        f.gas_metals_new = np.where(out_of, 0.0, f.gas_metals_new)
        f.dust_new = np.where(out_of, 0.0, f.dust_new)


def run(pressure):
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z = d["hm"][pick], d["z"]
    t = utils.time_at_z(z)
    shell = AccumulatingShell(sn_per_msun(cfg.sn), len(hm), pressure)
    shell.cosmic_time = t
    integrator = GridIntegrator(cfg)
    integrator.edit_chain = lambda chain: chain.replace("feedback", NoWind()).insert_after("floors", shell)
    state, _ = integrator.run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)
    print(f"done: pressure={pressure}; {len(shell.ejections)} ejections", flush=True)
    return {"m0": d["m0"][pick], "hm": hm, "z": z, "stars": state.stars_mass, "ejections": np.array(shell.ejections).reshape(-1, 2)}


def check():
    """In an unchanging halo with constant star formation the pressure bubble must keep its starting velocity while radiative."""
    shell = Shell(0.0, 10.0, 0.05, 1.57e7, sn_per_msun(config.override().sn))
    dt, bubble = 1 * MYR, None
    for _ in range(3):
        bubble = advance(shell, bubble, dt, 0.13, True)
    R, expected = bubble[0], shell.start_velocity("energy", k=0) * 3 * dt
    print(f"check: R after 3 Myr {R / KPC:.4f} kpc, constant-velocity solution {expected / KPC:.4f} kpc")


def main():
    check()
    with Pool(2) as pool:
        results = pool.map(run, [True, False], chunksize=1)
    before = np.load(OUT / "shell_coupled.npz")
    hm, z, m0 = results[0]["hm"], results[0]["z"], results[0]["m0"]
    masses = np.unique(m0)
    old = ["model's own feedback", "no stellar feedback", "shell, pressure, b = 1", "shell, pressure, b = 100"]
    new = ["one bubble, pressure", "one bubble, no pressure"]
    saved = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        lines = [("Moster et al. (2018)", moster(M, z_s), "k", "-")]
        lines += [(n, np.array([np.median(before[f"stars_z{z_s:g}_{n}"][m0 == m]) for m in masses]), c, "--")
                  for n, c in zip(old, ("C0", "0.5", "C4", "C1"))]
        for n, r, c in zip(new, results, ("C3", "C2")):
            saved[f"stars_z{z_s:g}_{n}"] = r["stars"][:, j]
            lines.append((n, np.array([np.median(r["stars"][m0 == m, j]) for m in masses]), c, "-"))
        print(f"\nz = {z_s}:  slope {lo:.1f}-{hi:.1f}   slope all   log M*/M_h at each final mass")
        for name, stars, colour, style in lines:
            with np.errstate(divide="ignore"):
                print(f"  {name:28s} {slope(M, stars, lo, hi):8.2f}  {slope(M, stars, 0, 20):8.2f}    {np.round(np.log10(stars / M), 2)}")
            axis.loglog(M, stars, style, color=colour, marker=".", label=name)
        axis.set_title(f"z = {z_s:g}")
        axis.set_xlabel(r"M$_h$ [M$_\odot$]")
    for name, r in zip(new, results):
        e = r["ejections"]
        print(f"\n{name}: ejections per history at each final mass, and median z")
        for m in masses:
            mine = e[np.isin(e[:, 0], np.flatnonzero(m0 == m))]
            print(f"  log {np.log10(m):5.2f}: {len(mine) / N_EACH:6.1f}   " + (f"{np.median(mine[:, 1]):.1f}" if len(mine) else "-"))
    axes[0].set_ylabel(r"M$_*$ [M$_\odot$]")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "shell_accumulate.png", dpi=150)
    np.savez(OUT / "shell_accumulate.npz", **saved)
    print(f"\nsaved {OUT / 'shell_accumulate.png'}")


if __name__ == "__main__":
    main()
