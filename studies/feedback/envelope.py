"""
The band of stellar mass-halo mass relations the model choices span, against Moster and Behroozi.

    python -m studies.feedback.envelope

Every member has stellar return (0.44):
    star formation   halo free-fall ("default") or molecular disc
    wind             the model's mass-loaded wind, or the bubble (internal pressure)
    inflow           at once, or through a reservoir on max(t_cool, t_ff) or on t_ff; the bubble also with a heated reservoir
The bubble members are read from reservoir.py and heating.py; the wind members are run here. It spans choices of model, with
the physical inputs (supernova energy, star formation efficiency, return fraction) held fixed. Writes OUT/shell_envelope.*.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import reservoir as base
from .common import OUT, moster
from .coupled import slope

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "papers" / "hzbh" / "scripts"))
from gen_shmr_highz_compare import behroozi13_mstar, moster13_mstar  # noqa: E402

LAWS = ("default", "molecular")
RATES = (None, "cooling", "free fall")


def behroozi19(mh, z):
    """Behroozi et al. (2019), Table J1: true stellar mass, centrals, intrahalo light excluded. Fitted above 10^10.5 Msun."""
    a = 1.0 / (1.0 + z)
    ln_a = np.log(a)
    eps = -1.431 + 1.757 * (a - 1) - 1.350 * ln_a - 0.218 * z
    m1 = 12.074 + 4.600 * (a - 1) - 4.423 * ln_a - 0.732 * z
    alpha = 1.974 - 2.468 * (a - 1) + 1.816 * ln_a + 0.182 * z
    beta = 0.470 - 0.875 * (a - 1) - 0.487 * z
    gamma, delta = 10 ** (-1.160 - 3.634 * (a - 1) - 1.219 * z), 0.382
    x = np.log10(mh) - m1
    return 10 ** (m1 + eps - np.log10(10 ** (-alpha * x) + 10 ** (-beta * x)) + gamma * np.exp(-0.5 * (x / delta) ** 2))


TARGETS = (("Moster et al. (2013)", moster13_mstar, "k", "-."), ("Moster et al. (2018)", moster, "k", "-"),
           ("Behroozi et al. (2013)", behroozi13_mstar, "0.35", "--"),
           ("Behroozi et al. (2019)", behroozi19, "0.35", ":"))


def run_wind(case):
    law, rate = case
    return base.run((law, rate, False), wind=True)


def main():
    cases = [(law, rate) for law in LAWS for rate in RATES]
    with Pool(len(cases)) as pool:
        winds = pool.map(run_wind, cases, chunksize=1)
    hm, z, m0 = winds[0]["hm"], winds[0]["z"], winds[0]["m0"]
    masses = np.unique(m0)
    bubble = np.load(OUT / "shell_reservoir.npz")
    heated = np.load(OUT / "shell_heating.npz")
    saved = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda x: np.array([np.median(x[m0 == m]) for m in masses])
        groups = {"mass-loaded wind": {f"{law}, {rate or 'at once'}": median(r["stars"][:, j]) for (law, rate), r in zip(cases, winds)},
                  "bubble": {}}
        for law in LAWS:
            for rate in RATES:
                key = f"stars_z{z_s:g}_{base.label((law, rate, True))}"
                groups["bubble"][f"{law}, {rate or 'at once'}"] = median(bubble[key])
            groups["bubble"][f"{law}, heated"] = median(heated[f"stars_z{z_s:g}_{law}_heat kept"])
        print(f"\nz = {z_s}: log M*/M_h at log M_h = {np.round(np.log10(M), 1)}; slope {lo:.1f}-{hi:.1f}")
        for (name, members), colour in zip(groups.items(), ("C1", "C0")):
            stack = np.array(list(members.values()))
            slopes = [slope(M, s, lo, hi) for s in stack]
            saved[f"low_z{z_s:g}_{name}"], saved[f"high_z{z_s:g}_{name}"] = stack.min(0), stack.max(0)
            print(f"  {name:24s} low  {np.round(np.log10(stack.min(0) / M), 2)}")
            print(f"  {'':24s} high {np.round(np.log10(stack.max(0) / M), 2)}   slopes {min(slopes):.2f} to {max(slopes):.2f}")
            ax.fill_between(M, stack.min(0) / M, stack.max(0) / M, color=colour, alpha=0.4, label=name)
        for name, relation, colour, style in TARGETS:
            target = relation(M, z_s)
            print(f"  {name:24s}      {np.round(np.log10(target / M), 2)}   slope {slope(M, target, lo, hi):.2f}")
            ax.plot(M, target / M, color=colour, ls=style, lw=1.8, label=name)
        if M[0] < 10**10.5:
            ax.axvspan(M[0], min(10**10.5, M[-1]), color="0.92", zorder=0)
        ax.set(xscale="log", yscale="log", title=f"z = {z_s:g}", xlabel=r"M$_h$ [M$_\odot$]", xlim=(M[0], M[-1]))
    axes[0].set_ylabel(r"M$_*$ / M$_h$")
    axes[0].legend(fontsize=8)
    fig.suptitle("Grey: below 10$^{10.5}$ M$_\\odot$, where the published relations are extrapolated", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "shell_envelope.png", dpi=150)
    np.savez(OUT / "shell_envelope.npz", **saved)
    print(f"\nsaved {OUT / 'shell_envelope.png'}")


if __name__ == "__main__":
    main()
