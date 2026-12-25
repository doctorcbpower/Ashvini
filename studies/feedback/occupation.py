"""
Occupation fraction and stellar mass of occupied haloes, separately, from the sampled-star runs of photo_events.py.

    python -m studies.feedback.occupation

UV background on, supernova winds on. M* is the surviving mass, (1 - return fraction) times the mass formed. A halo is
occupied if M* is at least the threshold. The observed relations are extrapolated below their fitted range.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import lowmass as l
from . import photo_events as pe
from .common import OUT, moster

SURVIVING = 1.0 - l.base.RETURN
THRESHOLDS = (1.0, 100.0, 1000.0)      # Msun
RELATIONS = (("Moster 2013", l.moster13_mstar, "k-."), ("Moster 2018", moster, "k-"),
             ("Behroozi 2013", l.behroozi13_mstar, "k--"), ("Behroozi 2019", l.behroozi19, "k:"))


def masses(sampler, photo):
    r = pe.load(sampler, photo, "sn", "uv")
    return [SURVIVING * r["stars"][r["m0"] == m] for m in pe.MASSES]


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    logm = np.log10(pe.MASSES)

    for sampler in pe.SAMPLERS:
        for photo in ("off", "uniform"):
            groups = masses(sampler, photo)
            print(f"\n{sampler}, photo {photo}   log M_h = {logm}")
            for t in THRESHOLDS:
                frac = np.array([np.mean(g >= t) for g in groups])
                # mass at which half are occupied, interpolated in log M_h
                half = np.interp(0.5, frac, logm) if frac[-1] >= 0.5 else np.nan
                print(f"  M* >= {t:6.0f}: fraction {np.round(frac, 2)}   half occupied at log M_h = {half:.2f}")
                if sampler == "stochastic" and photo == "uniform":
                    left.plot(pe.MASSES, frac, marker=".", label=rf"M$_*$ $\geq$ {t:.0f} M$_\odot$")
            q = np.array([np.percentile(g[g >= 1], [16, 50, 84]) if (g >= 1).any() else [np.nan] * 3 for g in groups])
            print("  occupied median M*", ["%.1e" % m for m in q[:, 1]])
            if photo == "uniform":
                colour, style = ("C0", "-") if sampler == "stochastic" else ("C1", "--")
                right.plot(pe.MASSES, q[:, 1], style, color=colour, marker=".", label=f"{'sampled' if sampler == 'stochastic' else 'smooth'} runs")
                right.fill_between(pe.MASSES, q[:, 0], q[:, 2], color=colour, alpha=0.2, lw=0)

    fine = np.logspace(8, 9, 50)
    for name, relation, style in RELATIONS:
        values = np.array([float(np.squeeze(relation(np.array([m]), 0.1))) for m in fine])
        right.plot(fine, values, style, lw=1, label=name)
        print(name, "at 10^8, 10^8.5, 10^9:", ["%.1e" % float(np.squeeze(relation(np.array([m]), 0.1))) for m in (1e8, 10**8.5, 1e9)])

    left.set(xscale="log", ylim=(-0.03, 1.03), xlabel=r"M$_h$ [M$_\odot$]", ylabel="fraction of haloes occupied", title="Occupation (sampled runs)")
    left.axvline(8.5e7, color="0.5", ls=":", lw=1)
    left.text(8.0e7, 0.75, "Nadler+2020\nhalf-occupation\nupper limit", ha="right", fontsize=8, color="0.3")
    left.legend(fontsize=8, loc="upper left")
    right.set(xscale="log", yscale="log", xlim=(8e7, 1.3e9), ylim=(0.5, 2e6), xlabel=r"M$_h$ [M$_\odot$]",
              ylabel=r"M$_*$ [M$_\odot$]", title="Stellar mass of occupied haloes")
    right.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "shell_occupation.png", dpi=150)
    print(f"saved {OUT / 'shell_occupation.png'}")


if __name__ == "__main__":
    main()
