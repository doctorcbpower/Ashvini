"""
Stellar metallicity and dust of the occupied haloes in the runs of reion_range.py.

    python -m studies.feedback.metals

Z_star is the total metal mass fraction of the stars (no Type Ia supernovae, so it is not [Fe/H]). The Kirby et al. (2013)
dwarf relation, [Fe/H] = -1.69 + 0.30 log10(M*/1e6 Msun), (their eq. 4,
rms 0.17 dex, fitted over about 10^3.7 to 10^8 Msun) is drawn for reference.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini.constants import Z_SUN

from . import photo_events as pe
from . import reion_range as rr
from .common import OUT


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for z_reion, colour in zip(rr.Z_REION, plt.cm.viridis(np.linspace(0.0, 0.85, len(rr.Z_REION)))):
        rr.select(z_reion)
        r = pe.load(*rr.CASE)
        occupied = r["stars"] >= 1
        mstar = rr.SURVIVING * r["stars"][occupied]
        logZ = np.log10(r["stars_metals"][occupied] / r["stars"][occupied] / Z_SUN)
        m0 = r["m0"][occupied]
        label = rf"z$_{{reion}}$ = {z_reion:g}"
        left.plot(mstar, logZ, ".", color=colour, ms=3, alpha=0.6, label=label)
        print(f"\nz_reion = {z_reion:g}")
        for m in pe.MASSES:
            g = m0 == m
            if g.sum() < 10:
                continue
            q = np.percentile(logZ[g], [16, 50, 84])
            dust = (r["dust"][occupied][g] / np.maximum(r["gas_metals"][occupied][g] + r["dust"][occupied][g], 1e-30))
            print(f"  log M_h {np.log10(m):.1f}  n {g.sum():3d}  log Z*/Zsun {q[1]:+.2f}  scatter {(q[2] - q[0]) / 2:.2f}"
                  f"  median M* {np.median(mstar[g]):.1e}  median M_dust {np.median(r['dust'][occupied][g]):.1e}  dust/(dust+gas metals) {np.median(dust):.2f}")
        bins = np.arange(0.0, 5.1, 0.5)
        which = np.digitize(np.log10(mstar), bins)
        points = [(10 ** (bins[i - 1] + 0.25), *np.percentile(logZ[which == i], [16, 50, 84])) for i in range(1, len(bins)) if (which == i).sum() >= 10]
        if points:
            x, lo, med, hi = map(np.array, zip(*points))
            right.plot(x, med, color=colour, marker=".", label=label)
            if z_reion == 8.0:
                right.fill_between(x, lo, hi, color=colour, alpha=0.2, lw=0)
            print("  in bins of log M*:", [f"{np.log10(a):.2f}: {b:+.2f} ({(c - d) / 2:.2f})" for a, b, c, d in zip(x, med, hi, lo)])
            if len(x) > 2:
                print(f"  slope of median log Z* with log M*: {np.polyfit(np.log10(x), med, 1)[0]:.2f}")

    m = np.logspace(0, 5, 50)
    right.plot(m, -1.69 + 0.30 * np.log10(m / 1e6), "k--", lw=1, label="Kirby+2013 [Fe/H], extrapolated")
    for ax, title in ((left, "Occupied haloes"), (right, "Medians (10 or more); band: 16th to 84th at z = 8")):
        ax.set(xscale="log", xlim=(1, 1e5), xlabel=r"M$_*$ [M$_\odot$]", ylabel=r"log Z$_*$/Z$_\odot$", title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "shell_metals.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_metals.png'}")


if __name__ == "__main__":
    main()
