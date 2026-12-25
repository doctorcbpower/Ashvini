"""
envelope.py with the physical inputs varied as well as the model choices.

    python -m studies.feedback.widen          run what is missing, then plot
    python -m studies.feedback.widen plot     plot what has been run

Ranges:
    feedback     supernova energy per stellar mass (bubble) or sn.epsilon_p, the mass loading's normalisation (wind): x0.5 to x2
    star formation   efficiency x0.5 to x2 (for the molecular law, the H2 depletion time divided by the same)
    return       fraction 0.3 to 0.5 (0.44 in the central runs)
Every model is run with all three at the end that gives most stars, and all three at the end that gives fewest. One model per
wind treatment and law (inflow at once) is also run with each input moved on its own, to show which matters and to check
that the ends are the extremes. Each run is kept in OUT/widen/. Writes OUT/shell_widened.png.
"""
import signal
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config

from . import heating
from . import reservoir as base
from .common import OUT
from .coupled import slope
from .envelope import LAWS, RATES, TARGETS

RUNS = OUT / "widen"
CENTRE = {"feedback": 1.0, "sfe": 1.0, "return": base.RETURN}
ENDS = {"most": {"feedback": 0.5, "sfe": 2.0, "return": 0.3}, "fewest": {"feedback": 2.0, "sfe": 0.5, "return": 0.5}}
LIMIT = 60      # seconds allowed for one bubble step before the bubble is dropped


def members():
    for law in LAWS:
        for rate in RATES:
            for wind in ("bubble", "wind"):
                yield wind, law, "at once" if rate is None else rate
        yield "bubble", law, "heated"


def jobs():
    out = [(m, "centre") for m in members() if m[0] == "wind"]      # central bubble runs are already on disk
    out += [(m, end) for m in members() for end in ENDS]
    out += [((wind, law, "at once"), f"{key}-{end}") for wind in ("bubble", "wind") for law in LAWS
            for key in CENTRE for end in ENDS]
    return out


def values(variant):
    if variant == "centre":
        return CENTRE
    if variant in ENDS:
        return ENDS[variant]
    key, end = variant.split("-")
    return {**CENTRE, key: ENDS[end][key]}


def path(job):
    (wind, law, inflow), variant = job
    return RUNS / f"{wind}_{law}_{inflow.replace(' ', '')}_{variant}.npz"


def run(job):
    (wind, law, inflow), variant = job
    v = values(variant)
    default = config.override()
    extra = {"sf.return_fraction": v["return"], "sf.efficiency": default.sf.efficiency * v["sfe"],
             "disc.h2_depletion_time_Gyr": default.disc.h2_depletion_time_Gyr / v["sfe"]}
    if wind == "wind":
        extra["sn.epsilon_p"] = default.sn.epsilon_p * v["feedback"]
    dropped = []
    advance = base.advance

    def guarded(*args):
        def stop(*_):
            raise TimeoutError

        signal.signal(signal.SIGALRM, stop)
        signal.alarm(LIMIT)
        try:
            return advance(*args)
        except TimeoutError:
            dropped.append(1)
            return None
        finally:
            signal.alarm(0)

    base.advance = guarded
    rate = {"at once": None, "heated": "cooling"}.get(inflow, inflow)
    bubble = heating.HeatingBubble if inflow == "heated" else base.Bubble

    def scaled(*args):
        b = bubble(*args)
        b.nu_SN *= v["feedback"]
        return b

    reservoir = heating.Heated if inflow == "heated" else base.Reservoir
    try:
        r = base.run((law, rate, wind == "bubble"), reservoir, scaled, wind=wind == "wind", extra=extra)
    finally:
        base.advance = advance
    np.savez(path(job), m0=r["m0"], hm=r["hm"], z=r["z"], stars=r["stars"])
    print(f"saved {path(job).stem}; bubble steps dropped: {len(dropped)}", flush=True)


def plot():
    missing = [path(j).stem for j in jobs() if not path(j).is_file()]
    if missing:
        print(f"{len(missing)} runs missing: {missing}")
    first = np.load(next(path(j) for j in jobs() if path(j).is_file()))
    hm, z, m0 = first["hm"], first["z"], first["m0"]
    masses = np.unique(m0)
    reservoir, heated = np.load(OUT / "shell_reservoir.npz"), np.load(OUT / "shell_heating.npz")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, z_s in zip(axes, (0.1, 2.0, 4.0)):
        j = int(np.argmin(np.abs(z - z_s)))
        M = np.array([np.median(hm[m0 == m, j]) for m in masses])
        lo, hi = np.log10(M[1]), np.log10(M[3])
        median = lambda x: np.array([np.median(x[m0 == m]) for m in masses])
        stars = {}
        for job in jobs():
            if path(job).is_file():
                stars[job] = median(np.load(path(job))["stars"][:, j])
        for law in LAWS:
            for rate in RATES:
                key = f"stars_z{z_s:g}_{base.label((law, rate, True))}"
                stars[("bubble", law, rate or "at once"), "centre"] = median(reservoir[key])
            stars[("bubble", law, "heated"), "centre"] = median(heated[f"stars_z{z_s:g}_{law}_heat kept"])
        print(f"\nz = {z_s}: log M*/M_h at log M_h = {np.round(np.log10(M), 1)}; slope {lo:.1f}-{hi:.1f}")
        for wind, name, colour in (("wind", "mass-loaded wind", "C1"), ("bubble", "bubble", "C0")):
            every = {k: s for k, s in stars.items() if k[0][0] == wind}
            stack = np.array(list(every.values()))
            central = np.array([s for k, s in every.items() if k[1] == "centre"])
            slopes = [slope(M, s, lo, hi) for s in stack]
            print(f"  {name:18s} low  {np.round(np.log10(stack.min(0) / M), 2)}")
            print(f"  {'':18s} high {np.round(np.log10(stack.max(0) / M), 2)}   slopes {min(slopes):.2f} to {max(slopes):.2f}")
            ax.fill_between(M, stack.min(0) / M, stack.max(0) / M, color=colour, alpha=0.2, label=f"{name}, inputs varied")
            ax.fill_between(M, central.min(0) / M, central.max(0) / M, color=colour, alpha=0.45, label=f"{name}, central")
            # one input at a time: the change in log M* from one end of its range to the other
            for law in LAWS:
                member = (wind, law, "at once")
                parts = []
                for key in CENTRE:
                    a, b = stars.get((member, f"{key}-most")), stars.get((member, f"{key}-fewest"))
                    if a is not None and b is not None:
                        parts.append(f"{key} {np.round(np.log10(a / b), 2)} slope {slope(M, b, lo, hi):.2f}/{slope(M, a, lo, hi):.2f}")
                print(f"    {law:10s} " + "; ".join(parts))
            # members that fall outside what the two ends give, by more than 0.05 dex
            ends = np.array([s for k, s in every.items() if k[1] in ENDS or k[1] == "centre"])
            beyond = max(np.max(np.log10(ends.min(0) / stack.min(0))), np.max(np.log10(stack.max(0) / ends.max(0))))
            print(f"    single variations reach {beyond:.2f} dex beyond the ends")
        for name, relation, colour, style in TARGETS:
            target = relation(M, z_s)
            print(f"  {name:24s} {np.round(np.log10(target / M), 2)}   slope {slope(M, target, lo, hi):.2f}")
            ax.plot(M, target / M, color=colour, ls=style, lw=1.8, label=name)
        if M[0] < 10**10.5:
            ax.axvspan(M[0], min(10**10.5, M[-1]), color="0.93", zorder=0)
        ax.set(xscale="log", yscale="log", title=f"z = {z_s:g}", xlabel=r"M$_h$ [M$_\odot$]", xlim=(M[0], M[-1]))
    axes[0].set_ylabel(r"M$_*$ / M$_h$")
    axes[0].legend(fontsize=7)
    fig.suptitle("Grey: below 10$^{10.5}$ M$_\\odot$, where the published relations are extrapolated", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "shell_widened.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_widened.png'}")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    if "plot" not in sys.argv[1:]:
        todo = [j for j in jobs() if not path(j).is_file()]
        # the wind runs are quick: do them first
        todo.sort(key=lambda j: j[0][0] != "wind")
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    plot()


if __name__ == "__main__":
    main()
