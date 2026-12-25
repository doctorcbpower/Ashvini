"""
A single impulsive injection of energy into an isothermal halo (halo and gas as in shell.py), cooled only by the gas it sweeps up.

    python -m studies.feedback.blast

The energy E = e M_star is released at t = 0. Before cooling, total energy is conserved, E = E_th + A R v^2 / 2 + F_g R, and the
hot gas pushes a thin shell, d(A R v)/dt = 2 E_th / R - F_g. The gas just swept up is shocked at speed v to
T = 3 mu m_p v^2 / (16 k), at four times the ambient gas density at R. When its cooling time falls below the age of the
blast, the shell is radiative, and two cases follow:

    no internal pressure    all thermal energy is lost; d(A R v)/dt = -F_g
    internal pressure       the interior keeps the thermal energy E_c it had at cooling and loses it only by expanding,
                            E_th = E_c (R_c / R)^2; d(A R v)/dt = 2 E_th / R - F_g (the interior never radiates: an upper bound)
Cooling is processes.hot_halo_correa18.cooling_function_cie (approximate; T clipped below 1e5 K).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from ashvini import config
from ashvini.constants import k_B, m_p
from ashvini.processes.cooling import shock_temperature
from ashvini.processes.hot_halo_correa18 import X_H, cooling_function_cie
from ashvini.processes.imf import sn_per_msun

from .common import OUT
from .shell import EPSILON, F_B, F_GAS, HALOES, KMS, KPC, MYR, T_FB, Shell

MU = 0.59
METALS = {0.0: 0.13, 4.0: 0.05}   # gas metallicity in Zsun at z, from the default model (studies/feedback/escape.py)
T_END = 1000 * MYR


def cooling_time(shell, R, v, Z_rel):
    """(shock temperature K, cooling time s) of the gas being swept up at radius R by a shell of speed v."""
    T = shock_temperature(v, MU)
    rho = shell.A / (np.pi * R ** 2)              # four times the ambient gas density
    n_H = X_H * rho / m_p
    return T, 1.5 * rho / (MU * m_p) * k_B * T / (n_H ** 2 * cooling_function_cie(T, Z_rel))


def solve(shell, E, Z_rel):
    """dict: t, R, v along the whole path, and the state at cooling (None if the shell stalls first)."""
    A, F = shell.A, shell.F_g
    t0 = 1e-5 * MYR
    R0 = (3 * E * t0 ** 2 / A) ** (1 / 3)         # the self-similar solution without gravity
    v0 = 2 * R0 / (3 * t0)
    scale = np.array([R0, A * R0 * v0])

    def state(y):
        R, p = (np.asarray(y).T * scale).T
        return R, p / (A * R)

    def hot(t, y):
        R, v = state(y)
        E_th = E - 0.5 * A * R * v ** 2 - F * R
        return np.array([v, 2 * E_th / R - F]) / scale

    def cools(t, y):
        R, v = state(y)
        return np.log(cooling_time(shell, R, max(v, 1.0), Z_rel)[1] / t)

    def stalls(t, y):
        return y[1]

    for event in (cools, stalls):
        event.terminal, event.direction = True, -1
    sol = solve_ivp(hot, (t0, T_END), [1.0, 1.0], events=(cools, stalls), rtol=1e-8, atol=1e-12, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    t = np.geomspace(t0, sol.t[-1], 400)
    R, v = state(sol.sol(t))
    if not sol.t_events[0].size:
        return {"t": t, "R": R, "v": v, "cool": None}
    t_c, (R_c, v_c) = sol.t[-1], state(sol.y[:, -1])
    # momentum driven from here: R^2 = R_c^2 + 2 R_c v_c tau - 2 sigma^2 tau^2, up to turnaround
    s2 = shell.sigma ** 2
    tau = np.geomspace(1e-3 * t_c, min(R_c * v_c / (2 * s2), T_END), 400)
    R2 = np.sqrt(R_c ** 2 + 2 * R_c * v_c * tau - 2 * s2 * tau ** 2)
    v2 = (R_c * v_c - 2 * s2 * tau) / R2
    # with internal pressure: the interior expands adiabatically, and newly swept gas radiates its shock heat
    E_c = E - 0.5 * A * R_c * v_c ** 2 - F * R_c

    def pushed(t, y):
        R, v = state(y)
        return np.array([v, 2 * E_c * (R_c / R) ** 2 / R - F]) / scale

    after = solve_ivp(pushed, (t_c, T_END), sol.y[:, -1], events=stalls, rtol=1e-8, atol=1e-12, dense_output=True)
    if not after.success:
        raise RuntimeError(after.message)
    tp = np.geomspace(t_c, after.t[-1], 400)
    Rp, vp = state(after.sol(tp))
    pressure = {"t": np.concatenate([t, tp]), "R": np.concatenate([R, Rp]), "v": np.concatenate([v, vp])}
    cool = {"E_frac": E_c / E, "t": t_c, "R": R_c, "v": v_c, "T": cooling_time(shell, R_c, v_c, Z_rel)[0]}
    return {"t": np.concatenate([t, t_c + tau]), "R": np.concatenate([R, R2]), "v": np.concatenate([v, v2]), "cool": cool,
            "pressure": pressure}


def main():
    nu_SN = sn_per_msun(config.override().sn)
    OUT.mkdir(parents=True, exist_ok=True)
    for z, log_mass in HALOES:
        fiducial = EPSILON * F_B * 10 ** log_mass
        Z_rel = METALS[z]
        print(f"\nz = {z:g}, log M_h = {log_mass}, Z = {Z_rel} Zsun")
        print("    f_g    M_star    cools at: t [Myr]  R [kpc]  v [km/s]     T [K]   R_max/R_vir: no pressure, pressure;  E_th/E at cooling")
        runs = {}
        for f_gas in (0.01, F_GAS, F_B):
            for m_star in (0.1 * fiducial, fiducial, 10 * fiducial):
                shell = Shell(z, log_mass, f_gas, m_star, nu_SN)
                out = runs[f_gas, m_star] = solve(shell, shell.L * T_FB, Z_rel)
                c, reach = out["cool"], out["R"].max() / shell.R_vir
                head = f"  {f_gas:5.3f}  {m_star:.1e}"
                # the cooling event only sees a crossing, so look separately for gas that is cooling from the outset
                if cooling_time(shell, out["R"][0], out["v"][0], Z_rel)[1] < out["t"][0]:
                    print(f"{head}    cools from the outset (the hot-phase path shown here does not apply)")
                elif c is None:
                    print(f"{head}    does not cool within 1 Gyr             {reach:8.2f}")
                else:
                    print(f"{head}    {c['t'] / MYR:17.3g}  {c['R'] / KPC:7.3g}  {c['v'] / KMS:8.0f}  {c['T']:8.1e}   {reach:8.2f}  {out['pressure']['R'].max() / shell.R_vir:8.2f}  {c['E_frac']:6.2f}")

        columns = (([(F_GAS, fiducial * x, f"{fiducial * x:.1e}") for x in (0.1, 1, 10)], r"$M_*$", rf"$f_g$ = {F_GAS}"),
                   ([(f, fiducial, f"{f}") for f in (0.01, F_GAS, F_B)], r"$f_g$", rf"$M_*$ = {fiducial:.1e} M$_\odot$"))
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
        for col, (lines, name, held) in enumerate(columns):
            for colour, (f_gas, m_star, label) in zip(("C0", "C1", "C3"), lines):
                out = runs[f_gas, m_star]
                for row, (key, unit) in enumerate((("R", KPC), ("v", KMS))):
                    axes[row, col].loglog(out["t"] / MYR, out[key] / unit, color=colour,
                                          label=f"{name} = {label}" if row == 0 else None)
                    if out["cool"] is not None:
                        q = out["pressure"]
                        axes[row, col].loglog(q["t"] / MYR, q[key] / unit, "--", color=colour)
                        axes[row, col].plot(out["cool"]["t"] / MYR, out["cool"][key] / unit, "o", color=colour)
            shell = Shell(z, log_mass, F_GAS, fiducial, nu_SN)
            axes[0, col].axhline(shell.R_vir / KPC, color="0.6", lw=0.8)
            axes[1, col].axhline(shell.sigma / KMS, color="0.6", lw=0.8, ls=":")
            axes[0, col].set_title(held)
            axes[0, col].legend(fontsize=8)
            axes[1, col].set_xlabel("t [Myr]")
        axes[0, 0].set_ylabel("R [kpc]")
        axes[1, 0].set_ylabel("v [km/s]")
        axes[0, 0].set_xlim(1e-3, 1000)
        axes[1, 0].set_ylim(1, 3000)
        fig.suptitle(f"z = {z:g}, log M_h = {log_mass}: single blast; dot marks where the swept-up gas cools "
                     "\n(after it: solid no internal pressure, dashed with; grey: R_vir, sigma)", fontsize=10)
        fig.tight_layout()
        path = OUT / f"blast_z{z:g}_m{log_mass}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
