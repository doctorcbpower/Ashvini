"""
blast.py with the energy e M_star injected at a constant rate over T_FB instead of all at once; same halo, gas and cooling rule.

    python -m studies.feedback.spread

The swept-up gas is radiative while its cooling time is shorter than the age (or its shock is below 1e4 K). While it is not,
its shock heat adds to the pressure, d E_th/dt = L - (2 E_th / R) v + A v^3 / 2, and d(A R v)/dt = 2 E_th / R - F_g.

    no internal pressure    radiative shell: d(A R v)/dt = pdot - F_g, pdot = 2 L / v_w (the ejecta wind); E_th = 0
    internal pressure       radiative shell: the interior is still fed and never radiates,
                            d E_th/dt = L - (2 E_th / R) v (King's energy-driven shell; an upper bound)

At early times the velocity is constant and t_cool / t grows as t, so the shell starts radiative and may stop being so during
the injection. It is not allowed to become radiative again until the injection has ended.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from ashvini import config
from ashvini.processes.imf import sn_per_msun

from .blast import METALS, T_END, cooling_time
from .common import OUT
from .shell import EPSILON, F_B, F_GAS, HALOES, KMS, KPC, MYR, T_FB, Shell

T_HOT = 1.0e4   # K; a slower shock makes no hot gas


def radiative(shell, t, R, v, Z_rel):
    T, t_cool = cooling_time(shell, R, max(v, 1.0), Z_rel)
    return T < T_HOT or t_cool < t


def solve(shell, Z_rel, pressure):
    """
    dict: t, R, v; t_hot and t_cool, the times the shell stops being and again becomes radiative (None if it does not);
    energy, the largest amount by which E_th + kinetic + gravitational exceeds the energy injected, as a fraction of it.
    None if the shell never moves.
    """
    A, F, L, pdot = shell.A, shell.F_g, shell.L, shell.pdot
    v0 = shell.start_velocity("energy", k=0) if pressure else shell.start_velocity("momentum")
    if v0 <= 0:
        return None

    # radiative start at constant velocity; t_cool grows as R^2 = (v0 t)^2, so it equals t at t = 1 / t_cool(t = 1 s)
    T, c = cooling_time(shell, v0, v0, Z_rel)
    t_hot = 1.0 / c if T >= T_HOT else np.inf
    t1 = min(t_hot, T_FB)
    R1 = v0 * t1
    E1 = 0.5 * R1 * (A * v0 ** 2 + F) if pressure else 0.0
    scale = np.array([R1, A * R1 * v0, L * t1])
    t_start = np.geomspace(1e-4 * t1, t1, 100)
    ts, Rs, vs = [t_start], [v0 * t_start], [np.full(100, v0)]
    excess = 0.0

    def run(start, end, y, hot, on, events=None):
        nonlocal excess

        def rhs(t, y):
            R, p, E = y * scale
            v = p / (A * R)
            drive = 2 * E / R                                  # 4 pi R^2 P
            if not (hot or pressure):
                return np.array([v, on * pdot - F, 0.0]) / scale
            heat = on * L - drive * v + (0.5 * A * v ** 3 if hot else 0.0)
            return np.array([v, drive - F, heat]) / scale

        sol = solve_ivp(rhs, (start, end), y / scale, events=events, method="LSODA", rtol=1e-8, atol=1e-12, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        t = np.geomspace(start, sol.t[-1], 300)
        R, p, E = sol.sol(t) * scale[:, None]
        v = p / (A * R)
        injected = L * np.minimum(t, T_FB)
        excess = max(excess, np.max((E + 0.5 * A * R * v ** 2 + F * R - injected) / injected))
        ts.append(t), Rs.append(R), vs.append(v)
        return sol, sol.y[:, -1] * scale

    y = np.array([R1, A * R1 * v0, E1])
    hot = t_hot < T_FB
    if hot:
        _, y = run(t1, T_FB, y, True, 1.0)

    def recools(t, z):
        R, p, _ = z * scale
        T, t_cool = cooling_time(shell, R, max(p / (A * R), 1.0), Z_rel)
        return -1.0 if T < T_HOT else np.log(t_cool / t)

    def stalls(t, z):
        return z[1]
    for event in (recools, stalls):
        event.terminal, event.direction = True, -1

    start, t_cool = T_FB, None
    if hot and radiative(shell, T_FB, y[0], y[1] / (A * y[0]), Z_rel):
        t_cool, hot = T_FB, False
    elif hot:
        sol, y = run(T_FB, T_END, y, True, 0.0, (recools, stalls))
        start = sol.t[-1]
        if sol.t_events[0].size:
            t_cool, hot = start, False
    if not hot and start < T_END and y[1] > 0:
        if not pressure:
            y[2] = 0.0
        run(start, T_END, y, False, 0.0, (stalls,))

    return {"t": np.concatenate(ts), "R": np.concatenate(Rs), "v": np.concatenate(vs), "energy": excess,
            "t_hot": t_hot if t_hot < T_FB else None, "t_cool": t_cool}


def main():
    nu_SN = sn_per_msun(config.override().sn)
    OUT.mkdir(parents=True, exist_ok=True)
    when = lambda t: "   never" if t is None else f"{t / MYR:8.3g}"
    for z, log_mass in HALOES:
        fiducial = EPSILON * F_B * 10 ** log_mass
        print(f"\nz = {z:g}, log M_h = {log_mass}   (times in Myr; R in kpc at {T_FB / MYR:.0f} Myr)")
        print("    f_g    M_star   case         hot from  cools at   R(30)   R_max/R_vir   energy excess")
        runs = {}
        for f_gas in (0.01, F_GAS, F_B):
            for m_star in (0.1 * fiducial, fiducial, 10 * fiducial):
                shell = Shell(z, log_mass, f_gas, m_star, nu_SN)
                for pressure in (False, True):
                    out = runs[f_gas, m_star, pressure] = solve(shell, METALS[z], pressure)
                    head = f"  {f_gas:5.3f}  {m_star:.1e}  {'pressure' if pressure else 'no pressure':11s}"
                    if out is None:
                        print(f"{head}  never moves")
                        continue
                    print(f"{head}  {when(out['t_hot'])}  {when(out['t_cool'])}  {np.interp(T_FB, out['t'], out['R']) / KPC:6.2f}"
                          f"   {out['R'].max() / shell.R_vir:8.2f}      {out['energy']:9.1e}   min v {out['v'].min() / KMS:.1f}")

        columns = (([(F_GAS, fiducial * x, f"{fiducial * x:.1e}") for x in (0.1, 1, 10)], r"$M_*$", rf"$f_g$ = {F_GAS}"),
                   ([(f, fiducial, f"{f}") for f in (0.01, F_GAS, F_B)], r"$f_g$", rf"$M_*$ = {fiducial:.1e} M$_\odot$"))
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
        for col, (lines, name, held) in enumerate(columns):
            for colour, (f_gas, m_star, label) in zip(("C0", "C1", "C3"), lines):
                for pressure, style in ((False, "-"), (True, "--")):
                    out = runs[f_gas, m_star, pressure]
                    if out is None:
                        continue
                    for row, (key, unit) in enumerate((("R", KPC), ("v", KMS))):
                        axes[row, col].loglog(out["t"] / MYR, out[key] / unit, style, color=colour,
                                              label=f"{name} = {label}" if row == 0 and pressure else None)
                        for when_, face in ((out["t_hot"], colour), (out["t_cool"], "white")):
                            if when_ is not None:
                                axes[row, col].plot(when_ / MYR, np.interp(when_, out["t"], out[key]) / unit, "o",
                                                    color=colour, markerfacecolor=face)
            shell = Shell(z, log_mass, F_GAS, fiducial, nu_SN)
            axes[0, col].axhline(shell.R_vir / KPC, color="0.6", lw=0.8)
            axes[1, col].axhline(shell.sigma / KMS, color="0.6", lw=0.8, ls=":")
            for row in (0, 1):
                axes[row, col].axvline(T_FB / MYR, color="0.8", lw=0.8)
            axes[0, col].set_title(held)
            axes[0, col].legend(fontsize=8)
            axes[1, col].set_xlabel("t [Myr]")
        axes[0, 0].set_ylabel("R [kpc]")
        axes[1, 0].set_ylabel("v [km/s]")
        axes[0, 0].set_xlim(1e-2, 1000)
        axes[0, 0].set_ylim(1e-3, None)
        axes[1, 0].set_ylim(1, 1000)
        fig.suptitle(f"z = {z:g}, log M_h = {log_mass}: energy over 30 Myr; solid no internal pressure, dashed with\n"
                     "filled dot: swept-up gas stays hot; open dot: cools again", fontsize=10)
        fig.tight_layout()
        path = OUT / f"spread_z{z:g}_m{log_mass}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
