"""
Radius and velocity of the shell swept up by stellar feedback in an isothermal halo: King (2005) applied to stars
(compare McLaughlin, King & Nayakshin 2006 for nuclear star clusters).

    python -m studies.feedback.shell

Halo: rho = sigma^2 / (2 pi G r^2), sigma^2 = G M_h / (2 R_vir). Gas density f_g rho, so the shell has mass A R with
A = 2 f_g sigma^2 / G, and gravity on it is the constant F_g = 4 f_g sigma^4 / G.

    momentum driven   d(A R v)/dt = pdot - F_g
    energy driven     d(A R v)/dt = 4 pi R^2 P - F_g
                      d(2 pi R^3 P)/dt = L - P d(4 pi R^3 / 3)/dt - k F_g v

k = 1 is the form of the energy equation in King (2005) as recalled (not checked against the paper); k = 0 counts the work
against gravity only once, inside the P dV term.

Regime (King's test): the wind shocks against the shell at radius R, to T = 3 mu m_p v_w^2 / (16 k) and density
4 Mdot / (4 pi R^2 v_w). It cools by free-free emission and by inverse Compton scattering of the young stars' light
(LIGHT_PER_MASS) and the CMB. Both cooling times are compared with the flow time R / v of the momentum-driven shell; the
cooling time grows as R^2 and the flow time as R, so the shell is momentum driven only inside the radius where they are equal.

The stars (mass M_star) inject energy e M_star at a constant rate for T_FB, then nothing. e = nu_SN E_SN from the default
IMF. The wind momentum rate is pdot = 2 L / v_w, v_w = sqrt(2 E_SN / M_EJ). Curves stop where the shell stalls.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ashvini import config
from ashvini.constants import G, Msun_g, k_B, m_p
from ashvini.cosmology import PLANCK18
from ashvini.processes.halo_structure import virial_radius_velocity
from ashvini.processes.imf import sn_per_msun

from .common import OUT

KPC, KMS, MYR = 3.0857e21, 1e5, 3.1557e13
E_SN = 1e51            # erg
M_EJ = 10.0            # Msun ejected per supernova
T_FB = 30 * MYR        # duration of the injection
F_B = 0.157            # cosmic baryon fraction, used only to set the fiducial M_star
F_GAS, EPSILON = 0.05, 0.01   # fiducial f_g and M_star / (F_B M_h)
HALOES = ((0.0, 10.0), (4.0, 8.6))   # (z, log10 M_h)
MU = 0.6               # mean molecular weight of the ionised wind
LIGHT_PER_MASS = 1e3   # Lsun per Msun of young stars
L_SUN, C, SIGMA_T, M_E, A_RAD, T_CMB = 3.828e33, 2.998e10, 6.652e-25, 9.109e-28, 7.566e-15, 2.725


class Shell:
    def __init__(self, z, log_mass, f_gas, m_star, nu_SN):
        R_vir, V_vir = virial_radius_velocity(10 ** log_mass * Msun_g, z, PLANCK18)
        self.R_vir, self.sigma = float(R_vir), float(V_vir) / np.sqrt(2)
        self.A = 2 * f_gas * self.sigma ** 2 / G
        self.F_g = 4 * f_gas * self.sigma ** 4 / G
        self.L = nu_SN * E_SN * m_star / T_FB
        self.v_w = np.sqrt(2 * E_SN / (M_EJ * Msun_g))
        self.pdot = 2 * self.L / self.v_w

    def start_velocity(self, mode, k=1):
        """The constant velocity of the shell while the stars are injecting, starting from R = 0; 0 if it cannot move out."""
        if mode == "momentum":
            return np.sqrt(max(self.pdot / self.A - 2 * self.sigma ** 2, 0.0))
        roots = np.roots([1.5 * self.A, 0.0, (1.5 + k) * self.F_g, -self.L])
        return float(roots[np.argmin(np.abs(roots.imag))].real)

    def solve(self, mode, k=1, t_end=200 * MYR):
        """(t, R, v) in (s, cm, cm/s); None if the shell never moves out."""
        v0 = self.start_velocity(mode, k)
        if v0 <= 0:
            return None
        t0 = 1e-3 * MYR
        R0 = v0 * t0
        # dimensionless state: R / R0, shell momentum / (A R0 v0), bubble energy / its initial value
        y0, scale = [1.0, 1.0], [R0, self.A * R0 * v0]
        if mode == "energy":
            y0.append(1.0)
            scale.append(0.5 * R0 * (self.A * v0 ** 2 + self.F_g))
        scale = np.array(scale)

        def rhs(t, y, on):
            s = y * scale
            R, p = s[0], s[1]
            v = p / (self.A * R)
            if mode == "momentum":
                d = [v, on * self.pdot - self.F_g]
            else:
                push = 2 * s[2] / R       # 4 pi R^2 P
                d = [v, push - self.F_g, on * self.L - (push + k * self.F_g) * v]
            return np.array(d) / scale

        def stall(t, y, on):
            return y[1]
        stall.terminal, stall.direction = True, -1

        t, s, start, y = [], [], t0, np.array(y0)
        for end, on in ((min(T_FB, t_end), 1.0), (t_end, 0.0)):
            if end <= start:
                break
            sol = solve_ivp(rhs, (start, end), y, args=(on,), events=stall, rtol=1e-8, atol=1e-10,
                            t_eval=np.geomspace(start, end, 300))
            if not sol.success:
                raise RuntimeError(sol.message)
            t.append(sol.t)
            s.append(sol.y * scale[:, None])
            if sol.status == 1:
                break
            start, y = end, sol.y[:, -1]
        t, s = np.concatenate(t), np.concatenate(s, axis=1)
        return t, s[0], s[1] / (self.A * s[0])


def cooling(shell, z, m_star, nu_SN, R):
    """(shock temperature K, free-free cooling time s, inverse Compton cooling time s) of the wind shocked at radius R."""
    T = 3 * MU * m_p * shell.v_w ** 2 / (16 * k_B)
    Mdot = nu_SN * M_EJ * m_star * Msun_g / T_FB
    rho = Mdot / (np.pi * R ** 2 * shell.v_w)
    # hydrogen and helium: n_e = 0.875 rho / m_p, sum of n_i Z^2 = rho / m_p; Gaunt factor 1.2
    emissivity = 1.42e-27 * np.sqrt(T) * 1.2 * 0.875 * (rho / m_p) ** 2
    t_ff = 1.5 * rho / (MU * m_p) * k_B * T / emissivity
    U = m_star * LIGHT_PER_MASS * L_SUN / (4 * np.pi * R ** 2 * C) + A_RAD * (T_CMB * (1 + z)) ** 4
    t_C = 3 * M_E * C / (4 * SIGMA_T * U)
    return T, t_ff, t_C


def cooling_radius(shell, z, m_star, nu_SN):
    """Radius (cm) inside which the shocked wind cools within the flow time of the momentum-driven shell; None if it cannot move."""
    v = shell.start_velocity("momentum")
    if v <= 0:
        return None
    excess = lambda logR: np.log(1 / sum(1 / t for t in cooling(shell, z, m_star, nu_SN, 10 ** logR)[1:]) * v / 10 ** logR)
    return 10 ** brentq(excess, 8.0, 22.5)   # up to 10 kpc


def regimes(z, log_mass, nu_SN):
    fiducial = EPSILON * F_B * 10 ** log_mass
    print("      f_g    M_star   t_cool/t_flow at 100 pc   cooling radius [pc]   reached at [yr]")
    for f_gas in (0.01, F_GAS, F_B):
        for m_star in (0.1 * fiducial, fiducial, 10 * fiducial):
            shell = Shell(z, log_mass, f_gas, m_star, nu_SN)
            R = 0.1 * KPC
            _, t_ff, t_C = cooling(shell, z, m_star, nu_SN, R)
            R_c = cooling_radius(shell, z, m_star, nu_SN)
            if R_c is None:
                print(f"    {f_gas:5.3f}  {m_star:.1e}   momentum-driven shell cannot move out")
                continue
            v = shell.start_velocity("momentum")
            chi = v / R / (1 / t_ff + 1 / t_C)
            print(f"    {f_gas:5.3f}  {m_star:.1e}   {chi:12.0f}   {R_c / KPC * 1e3:19.3g}   {R_c / v / MYR * 1e6:15.3g}")
    T, t_ff, t_C = cooling(Shell(z, log_mass, F_GAS, fiducial, nu_SN), z, fiducial, nu_SN, 0.1 * KPC)
    print(f"  shock temperature {T:.2e} K; at 100 pc, fiducial: free-free {t_ff / MYR:.3g} Myr, inverse Compton {t_C / MYR:.3g} Myr")


def figure(z, log_mass, nu_SN):
    fiducial = EPSILON * F_B * 10 ** log_mass
    columns = ((r"$M_*$", [(F_GAS, fiducial * x, f"{fiducial * x:.1e}") for x in (0.1, 1, 10)], rf"$f_g$ = {F_GAS}"),
               (r"$f_g$", [(f, fiducial, f"{f}") for f in (0.01, F_GAS, F_B)], rf"$M_*$ = {fiducial:.1e} M$_\odot$"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    for col, (name, runs, held) in enumerate(columns):
        for colour, (f_gas, m_star, label) in zip(("C0", "C1", "C3"), runs):
            shell = Shell(z, log_mass, f_gas, m_star, nu_SN)
            for mode, style in (("energy", "-"), ("momentum", "--")):
                out = shell.solve(mode)
                if out is None:
                    continue
                t, R, v = out
                axes[0, col].loglog(t / MYR, R / KPC, style, color=colour, label=f"{name} = {label}" if mode == "energy" else None)
                axes[1, col].loglog(t / MYR, v / KMS, style, color=colour)
        axes[0, col].set_title(held)
        axes[0, col].axhline(shell.R_vir / KPC, color="0.6", lw=0.8)
        axes[1, col].axhline(shell.sigma / KMS, color="0.6", lw=0.8, ls=":")
        for row in (0, 1):
            axes[row, col].axvline(T_FB / MYR, color="0.8", lw=0.8)
        axes[0, col].legend(fontsize=8)
        axes[1, col].set_xlabel("t [Myr]")
    axes[0, 0].set_ylabel("R [kpc]")
    axes[1, 0].set_ylabel("v [km/s]")
    axes[0, 0].set_xlim(0.1, 200)
    axes[0, 0].set_ylim(1e-3, None)
    axes[1, 0].set_ylim(1, None)
    fig.suptitle(f"z = {z:g}, log M_h = {log_mass}: solid energy driven, dashed momentum driven "
                 "(grey: R_vir, sigma, end of injection)", fontsize=10)
    fig.tight_layout()
    path = OUT / f"shell_z{z:g}_m{log_mass}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    nu_SN = sn_per_msun(config.override().sn)
    OUT.mkdir(parents=True, exist_ok=True)
    for z, log_mass in HALOES:
        m_star = EPSILON * F_B * 10 ** log_mass
        s = Shell(z, log_mass, F_GAS, m_star, nu_SN)
        crit = m_star * s.F_g / s.pdot
        print(f"\nz = {z:g}, log M_h = {log_mass}: sigma {s.sigma / KMS:.1f} km/s, R_vir {s.R_vir / KPC:.1f} kpc, v_w {s.v_w / KMS:.0f} km/s")
        print(f"  M_star {m_star:.2e}; momentum-driven shell moves out only for M_star > {crit:.2e} (f_g {F_GAS})")
        for label, mode, k in (("momentum", "momentum", 1), ("energy, k=1", "energy", 1), ("energy, k=0", "energy", 0)):
            out = s.solve(mode, k, t_end=1000 * MYR)
            if out is None:
                print(f"  {label:12s} does not move out")
                continue
            t, R, v = out
            print(f"  {label:12s} v during injection {s.start_velocity(mode, k) / KMS:6.1f} km/s, R at {T_FB / MYR:.0f} Myr "
                  f"{np.interp(T_FB, t, R) / KPC:6.2f} kpc, {'stalls' if t[-1] < 999 * MYR else 'still moving'} at "
                  f"{t[-1] / MYR:.0f} Myr, R = {R[-1] / KPC:.2f} kpc")
        regimes(z, log_mass, nu_SN)
        print(f"  saved {figure(z, log_mass, nu_SN)}")


if __name__ == "__main__":
    main()
