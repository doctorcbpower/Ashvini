"""
Photoionization: the Stromgren sphere of each halo's young stars, and the loss of ionized gas where it is unbound.

    python -m studies.feedback.photo          run what is missing, then analyse
    python -m studies.feedback.photo plot     analyse what has been run

The calculation is that made for the referee report on the discreteness paper (Stochastic_Occupation: src/stochocc/radiation.py
and referee_2026-12/stromgren_halos.py, copied here), put into the low-mass runs of lowmass.py and lowermass.py:

    Q          ionizing photons per second from the stars alive now: blackbody Q_H(m) for stars younger than their lifetime
    Q_rec      what the gas can absorb, case B, uniform density in R_vir, times `qfac`
    f_ion      min(1, Q / Q_rec), the ionized fraction; for uniform gas the Stromgren radius is R_vir f_ion^(1/3)
    removal    only if V_esc < c_s of the ionized gas: dM = f_ion M_gas (1 - exp(-dt c_s / R_vir)), and the gas does not return

Variants: "uniform" (qfac 1, T 1e4 K; the most gas removed), "hydrostatic" (qfac 7.8, the factor found for isothermal gas in
an NFW halo at z = 10, c = 5) and "hot" (uniform, 2e4 K). Differences from the response: the stars of a step are spread through
it and Q is averaged over it, stars come from the one-zone star formation law and not from sampled supernova progenitors, and
the IMF is Salpeter over 0.1 to 100 Msun, as for the supernovae here.

Only the H2 gate is run: under the HI gate no halo that forms stars has V_esc < c_s, at either temperature the answer is the
run without photoionization (checked for the uniform case by the "bound" count printed below). Each run is kept in OUT/photo/.
"""
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini.constants import Gyr_s, Msun_g, k_B, m_p
from ashvini.cosmology import PLANCK18
from ashvini.integrators.chain import Process
from ashvini.processes.halo_structure import virial_radius_velocity

from . import lowermass as low
from . import lowmass as l
from .common import OUT

SIG, HP, C_LIGHT, LSUN, EV = 5.6704e-5, 6.6261e-27, 2.9979e10, 3.828e33, 1.602e-12
X_H, NE_OVER_NH, ALPHA_B = 0.76, 1.0 + 0.24 / (4.0 * 0.76), 2.59e-13
VARIANTS = {"uniform": (1.0, 1e4), "hydrostatic": (7.8, 1e4), "hot": (1.0, 2e4)}
RANGES = ("lower", "low")
LOW = l.MASSES, l.CHUNKS, l.trees      # as lowmass defines them, before lowermass.setup() replaces them


def sound_speed(T):
    """cm/s, ionized gas (mu = 0.59)."""
    return np.sqrt(k_B * T / (0.59 * m_p))


def unbound(V_vir, cs):
    """Whether ionized gas of sound speed cs can leave: the escape speed sqrt(2) V_vir is below it."""
    return np.sqrt(2.0) * V_vir < cs


def ionized_loss(Q, gas, R_vir, cs, qfac, dt_s):
    """
    For Q photons/s in `gas` Msun spread uniformly inside R_vir (cm): the ionized fraction, and the fraction of the ionized gas
    that leaves an unbound halo in dt_s seconds. Scalars or arrays; used by both integrators' processes.
    """
    V = 4.0 / 3.0 * np.pi * R_vir ** 3
    n_H = X_H * gas * Msun_g / (m_p * V)
    Q_rec = qfac * ALPHA_B * NE_OVER_NH * n_H ** 2 * V          # recombinations per second
    f_ion = np.where((Q > 0) & (Q_rec > 0), np.minimum(Q / np.where(Q_rec > 0, Q_rec, 1.0), 1.0), 0.0)
    return f_ion, -np.expm1(-dt_s * cs / R_vir)


def blackbody_Q(m):
    """H-ionizing photons per second of a main-sequence star of mass m [Msun] (good to a factor of about 2)."""
    L = 1.0 / (1.0 / (14.0 * m ** 3) + 1.0 / (1.6e4 * m)) * LSUN
    Teff = 10 ** (5.0 - 0.55 / np.sqrt(m / 5.0))
    x0 = 13.6 * EV / (k_B * Teff)
    n = np.arange(1, 60)[:, None]
    I = np.sum(np.exp(-n * x0) * (x0 ** 2 / n + 2 * x0 / n ** 2 + 2 / n ** 3), axis=0)
    return 4 * np.pi * L / (4 * np.pi * SIG * Teff ** 4) * 2 * np.pi * (k_B * Teff) ** 3 / (HP ** 3 * C_LIGHT ** 2) * I


def _photon_tables(age_max=100.0, n_age=2001):
    """Ages [Myr], and the first and second integrals over age of Q per Msun formed (Salpeter, 0.1 to 100 Msun)."""
    m = np.logspace(-1, 2, 4000)
    xi = m ** -2.35
    age = np.linspace(0.0, age_max, n_age)
    alive = np.maximum(3.0, 1.0e4 * m ** -2.5)[None, :] > age[:, None]
    q = np.trapezoid(alive * (xi * blackbody_Q(m) * m), np.log(m), axis=1) / np.trapezoid(xi * m * m, np.log(m))
    step = age[1] - age[0]
    N = np.concatenate(([0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * step)))        # photons/s x Myr
    P = np.concatenate(([0.0], np.cumsum(0.5 * (N[1:] + N[:-1]) * step)))
    return age, q, N, P


AGE, QAGE, NAGE, PAGE = _photon_tables()


def second_integral(a):
    return np.where(a > AGE[-1], PAGE[-1] + NAGE[-1] * (a - AGE[-1]), np.interp(a, AGE, PAGE, left=0.0))


class Photoionization(Process):
    """After "floors": ionized gas leaves a halo it is not bound to."""
    name = "photoionization"

    def __init__(self, variant, cosmic_time, n_halos, return_fraction):
        self.qfac, T = VARIANTS[variant]
        self.cs = sound_speed(T)
        self.t = cosmic_time * 1e3                                   # Myr
        self.R = return_fraction
        self.formed = np.zeros((n_halos, len(cosmic_time)))
        self.first = 1
        self.f_ion_sum, self.lit_time, self.breakout_time = (np.zeros(n_halos) for _ in range(3))
        self.unbound_time, self.removed = np.zeros(n_halos), np.zeros(n_halos)

    def __call__(self, f):
        j, t = f.j, self.t
        self.formed[:, j] = np.broadcast_to(f.stars_formed, f.gas_new.shape) / (1.0 - self.R)
        while t[self.first] < t[j - 1] - AGE[-1]:
            self.first += 1
        k = np.arange(self.first, j + 1)
        t1, t2, s1, s2 = t[j - 1], t[j], t[k - 1], t[k]
        weight = second_integral(t2 - s1) - second_integral(t1 - s1) - second_integral(t2 - s2) + second_integral(t1 - s2)
        Q = self.formed[:, k] @ (weight / ((t2 - t1) * (s2 - s1)))   # mean over this step, photons/s

        ok = (f.halo_mass > 0) & (f.gas_new > 0)
        R_vir, V_vir = virial_radius_velocity(np.where(ok, f.halo_mass, 1e8) * Msun_g, f.z, PLANCK18)
        dt = t2 - t1                                                  # Myr
        f_ion, leaving = ionized_loss(Q, np.where(ok, f.gas_new, 0.0), R_vir, self.cs, self.qfac, dt * 1e-3 * Gyr_s)
        free = unbound(V_vir, self.cs)
        gone = np.where(free, f_ion * leaving, 0.0)

        lit = ok & (Q > 0)
        self.f_ion_sum += f_ion * dt
        self.lit_time += lit * dt
        self.breakout_time += (f_ion >= 1.0) * dt
        self.unbound_time += (lit & free) * dt
        self.removed += gone * np.where(ok, f.gas_new, 0.0)
        for name in ("gas_new", "gas_metals_new", "dust_new"):
            setattr(f, name, getattr(f, name) * (1.0 - gone))


def folder(span, variant):
    return OUT / "photo" / variant / span


def setup(span, variant):
    if span == "lower":
        low.setup()
    else:
        l.MASSES, l.CHUNKS, l.trees = LOW
    l.RUNS = folder(span, variant)
    return (low.MASSES, low.CHUNKS) if span == "lower" else (l.MASSES, l.CHUNKS)


def run(job):
    span, variant, chunk_job = job
    setup(span, variant)
    d = l.trees()
    n = len(d["hm"][chunk_job[-1]::l.CHUNKS])
    photo = Photoionization(variant, l.utils.time_at_z(d["z"]), n, l.base.RETURN)
    l.EXTRA = [photo]
    l.run(chunk_job)
    np.savez(l.path(chunk_job).with_suffix(".photo.npz"), f_ion=photo.f_ion_sum / np.maximum(photo.lit_time, 1e-30),
             lit=photo.lit_time, breakout=photo.breakout_time, unbound=photo.unbound_time, removed=photo.removed)


def jobs():
    out = []
    for span, chunks in (("lower", low.CHUNKS), ("low", 5)):
        for variant in VARIANTS:
            if span == "low" and variant != "uniform":
                continue
            out += [(span, variant, (law, fb, uv, "H2", c)) for law in l.LAWS for fb in l.FEEDBACKS for uv in l.UV for c in range(chunks)]
    return out


def path(job):
    return folder(job[0], job[1]) / ("_".join(map(str, job[2])) + ".npz")


def analyse():
    saved = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    for span in RANGES[::-1]:
        for variant in VARIANTS:
            if span == "low" and variant != "uniform":
                continue
            for law in l.LAWS:
                for fb in l.FEEDBACKS:
                    for uv in l.UV:
                        masses, chunks = setup(span, variant)
                        names = [(law, fb, uv, "H2", c) for c in range(chunks)]
                        if not all(l.path(j).is_file() for j in names):
                            print(f"missing: {span}, {variant}, {law}, {fb}, {uv}")
                            continue
                        r = l.load(law, fb, uv, "H2")
                        extra = [np.load(l.path(j).with_suffix(".photo.npz")) for j in names]
                        p = {k: np.concatenate([e[k] for e in extra]) for k in extra[0].files}
                        l.RUNS = OUT / ("lowermass" if span == "lower" else "lowmass")
                        ref = l.load(law, fb, uv, "H2")
                        groups = [r["m0"] == m for m in np.unique(r["m0"])]
                        med = lambda x: np.array([np.median(x["stars"][g][x["stars"][g] >= 1]) if (x["stars"][g] >= 1).any() else np.nan
                                                  for g in groups])
                        print(f"\n{span}, {variant}, {law}, {fb}, {l.NAMES[uv]}   log M_h = {np.log10(masses)}")
                        print(f"  fraction with stars   {np.round([np.mean(r['stars'][g] >= 1) for g in groups], 2)}"
                              f"  without: {np.round([np.mean(ref['stars'][g] >= 1) for g in groups], 2)}")
                        print(f"  dlog10 median M*      {np.round(np.log10(med(r) / med(ref)), 2)}")
                        print(f"  mean f_ion while lit  {['%.1e' % np.median(p['f_ion'][g]) for g in groups]}")
                        print(f"  broken out / lit      {np.round([p['breakout'][g].sum() / max(p['lit'][g].sum(), 1e-30) for g in groups], 3)}")
                        print(f"  unbound / lit         {np.round([p['unbound'][g].sum() / max(p['lit'][g].sum(), 1e-30) for g in groups], 3)}")
                        saved[span, variant, law, fb, uv] = med(r), med(ref)
    for row, law in enumerate(l.LAWS):
        for col, fb in enumerate(l.FEEDBACKS):
            ax = axes[row, col]
            for uv, colour in (("nouv", "C0"), ("uv", "C3")):
                for variant, style in zip(VARIANTS, ("-", "--", ":")):
                    if ("lower", variant, law, fb, uv) in saved:
                        ax.plot(low.MASSES, saved["lower", variant, law, fb, uv][0], style, color=colour, marker=".",
                                label=f"{l.NAMES[uv]}, {variant}")
                if ("lower", "uniform", law, fb, uv) in saved:
                    ax.plot(low.MASSES, saved["lower", "uniform", law, fb, uv][1], color=colour, lw=4, alpha=0.25,
                            label=f"{l.NAMES[uv]}, without")
            ax.set(xscale="log", yscale="log", title=f"{law} law, {fb}")
    for ax in axes[1]:
        ax.set_xlabel(r"M$_h$ at z = 0 [M$_\odot$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"median M$_*$ of haloes with stars [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_photo.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_photo.png'}")


def main():
    if "plot" not in sys.argv[1:]:
        for span in RANGES:
            setup(span, "uniform")
            l.trees()
        for j in jobs():
            folder(j[0], j[1]).mkdir(parents=True, exist_ok=True)
        todo = sorted((j for j in jobs() if not path(j).with_suffix(".photo.npz").is_file()), key=lambda j: j[2][1] == "bubble")
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    analyse()


if __name__ == "__main__":
    main()
