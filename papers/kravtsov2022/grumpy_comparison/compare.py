"""
Medians of both codes on the same trees, the z = 0 stellar-to-halo mass relation and two figures.

    python -m papers.kravtsov2022.grumpy_comparison.compare
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT, VARIANT_NAMES, ashvini, grumpy, moster

Z_SUN = 0.015


def median_tables():
    print("median GRUMPY | Ashvini, binned by z = 0 halo mass 1e8, 1e9, 1e10, 1e11 Msun")
    for name in VARIANT_NAMES:
        y, a = grumpy(name)["y"][:, :, -1], ashvini(name)
        q = {"M*": (y[:, 2], a["stars"])}
        if name == "fiducial":
            q["Mgas"] = (y[:, 1], a["gas"])
            q["Z*"] = (y[:, 4] / y[:, 2] / Z_SUN, a["stars_metals"] / np.maximum(a["stars"], 1e-30) / Z_SUN)
        for label, (g, mine) in q.items():
            cells = []
            for M in (1e8, 1e9, 1e10, 1e11):
                k = abs(np.log10(a["m0"] / M)) < 0.15
                cells.append("%.1e|%.1e" % (np.median(g[k]), np.median(mine[k])))
            print("%-10s %-4s " % (name, label) + "  ".join(cells))


def shmr():
    a, m0 = ashvini(), ashvini()["m0"]
    codes = {"GRUMPY": grumpy()["y"][:, 2, -1], "Ashvini": a["stars"]}
    edges = np.arange(7.5, 11.75, 0.5)
    x = 10 ** (0.5 * (edges[1:] + edges[:-1]))
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    q = {}
    for (name, y), c, ls, lw in zip(codes.items(), ("#8a7fc0", "k"), ("-", "--"), (5, 2)):
        q[name] = np.array([np.percentile(np.log10(y[(np.log10(m0) >= lo) & (np.log10(m0) < hi)]), [16, 50, 84])
                            for lo, hi in zip(edges[:-1], edges[1:])])
        for k, width in ((1, lw), (0, lw / 4), (2, lw / 4)):
            ax[0].plot(x, 10 ** q[name][:, k], ls, lw=width, color=c, label=name if k == 1 else None)
    mm = np.logspace(10.3, 11.7, 50)
    ax[0].plot(mm, moster(mm), color="#e76f51", lw=2, label="Moster+18 (fitted range only)")
    ax[0].set(yscale="log", ylabel=r"$M_\star\ (M_\odot)$, median and 16-84%")
    ax[0].legend()
    ax[1].plot(x, 10 ** (q["Ashvini"][:, 1] - q["GRUMPY"][:, 1]), "k.-")
    ax[1].axhline(1, color="0.5", lw=1)
    ax[1].set(xscale="log", ylim=(0.6, 1.4), xlabel=r"$M_h(z=0)\ (M_\odot)$", ylabel="Ashvini / GRUMPY")
    fig.tight_layout()
    fig.savefig(OUT / "shmr_z0.png", dpi=130)
    print("\nlog Mh | log M*: GRUMPY, Ashvini | ratio | Moster")
    for i, centre in enumerate(x):
        g, mine = q["GRUMPY"][i, 1], q["Ashvini"][i, 1]
        print("%.2f | %.2f %.2f | %.2f | %.2f" % (np.log10(centre), g, mine, 10 ** (mine - g), np.log10(moster(centre))))


def halo_by_halo():
    edges = np.arange(7.5, 11.75, 0.3)
    x = 10 ** (0.5 * (edges[1:] + edges[:-1]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, label, c in (("fiducial", r"$z_{rei}=6$", "#3b2f8c"), ("zrei9", r"$z_{rei}=9$", "#2a9d8f"), ("noUV", "no reionisation", "#e76f51")):
        lm = np.log10(ashvini(name)["m0"])
        for y, ls, lw, colour, text in ((grumpy(name)["y"][:, 2, -1], "-", 4, c, f"GRUMPY, {label}"), (ashvini(name)["stars"], "--", 1.8, "k", None)):
            ax[0].plot(x, [np.median(y[(lm >= lo) & (lm < hi)]) for lo, hi in zip(edges[:-1], edges[1:])], ls, lw=lw, color=colour,
                       alpha=0.6 if text else 1, label=text)
    ax[0].plot([], [], "k--", label="Ashvini (dashed, each case)")
    ax[0].set(xscale="log", yscale="log", xlabel=r"$M_h(z=0)\ (M_\odot)$", ylabel=r"median $M_\star\ (M_\odot)$")
    ax[0].legend(fontsize=8)
    ratio = ashvini()["stars"] / grumpy()["y"][:, 2, -1]
    ax[1].plot(ashvini()["m0"], ratio, ".", ms=3, color="#3b2f8c")
    ax[1].axhline(1, color="0.5", lw=1)
    ax[1].set(xscale="log", yscale="log", ylim=(0.2, 3), xlabel=r"$M_h(z=0)\ (M_\odot)$", ylabel=r"$M_\star$: Ashvini / GRUMPY, halo by halo")
    fig.tight_layout()
    fig.savefig(OUT / "same_trees.png", dpi=130)
    print("\nAshvini / GRUMPY in M*, halo by halo, 16/50/84:", np.percentile(ratio[np.isfinite(ratio)], [16, 50, 84]).round(2))


if __name__ == "__main__":
    median_tables()
    shmr()
    halo_by_halo()
