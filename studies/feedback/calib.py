"""
Ashvini on the main-progenitor histories of haloes in an Arepo-Solas box, compared halo by halo with the simulation at z = 7.

    python -m studies.feedback.calib          build histories if missing, run what is missing, compare
    python -m studies.feedback.calib plot     compare what has been run
    python -m studies.feedback.calib metals   compare metals (after the runs)

    simulation  CALIB (environment variable AREPO_CALIB): N256, box 1.5625 Mpc/h, star formation threshold 1000, efficiency 1, HM2012 UV background
    haloes      FoF groups with M200c >= 1e7 Msun at z = 7; stars and gas inside R200
    histories   main progenitor = the group at the previous snapshot holding most of the dark matter particles; M200c at
                z = 30, 20, 15, 12, 10, 9, 8, 7, log M linear in z between, extrapolated before the first detection
    Ashvini     sampled stars, photoionisation (1e4 K), supernova wind, UV background with z_reion = 7 (none before the
                comparison), 8 or 10; H2 gate fixed at 7e5 Msun, or the Lyman-Werner gate of lw.py
    M*          Ashvini's is mass formed; the simulation's is what its star particles still hold, about 20 per cent less
                (they lose mass to supernovae), so compare() understates the simulation by about 0.1 dex

Neither is a test of z = 0, and the two differ in cosmology slightly (PLANCK18 against Omega_m = 0.3121, h = 0.6751).
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from scipy.spatial import cKDTree

from . import lowmass as l
from . import lw
from . import photo_events as pe
from . import reion_range as rr
from .common import OUT

CALIB = Path(os.environ.get("AREPO_CALIB", "~/Currentwork/ArepoSolas/calib")).expanduser()
ROOT = OUT / "calib"
H, F_B, M_MIN, LAST = 0.6751, 0.0486 / 0.3121, 1e7, 7
CASES = [(zr, gate) for gate in ("h2", "lw") for zr in (7.0, 8.0, 10.0)]


def catalogue(n):
    with h5py.File(CALIB / f"fof_subhalo_tab_{n:03d}.hdf5") as f:
        if "Group" not in f or "Group_M_Crit200" not in f["Group"]:
            return None
        g = f["Group"]
        return dict(M=g["Group_M_Crit200"][:] * 1e10 / H, R=g["Group_R_Crit200"][:], pos=g["GroupPos"][:],
                    n_dm=g["GroupLenType"][:, 1].astype(np.int64))


def snapshot(n, parttype, keys):
    with h5py.File(CALIB / f"snap_{n:03d}.hdf5") as f:
        head = dict(f["Header"].attrs)
        return head, {k: f[parttype][k][:] for k in keys}


def build():
    """Histories and simulation properties of the z = 7 haloes."""
    last = catalogue(LAST)
    sel = np.flatnonzero(last["M"] >= M_MIN)
    head, dm = snapshot(LAST, "PartType1", ("ParticleIDs",))
    z_nodes = np.zeros(LAST + 1)
    z_nodes[LAST] = head["Redshift"]
    start = np.concatenate([[0], np.cumsum(last["n_dm"])])      # particles are stored group by group
    members = [dm["ParticleIDs"][start[i]:start[i + 1]] for i in sel]

    mass = np.full((len(sel), LAST + 1), np.nan)
    mass[:, LAST] = last["M"][sel]
    for n in range(LAST - 1, -1, -1):
        cat = catalogue(n)
        head, dm = snapshot(n, "PartType1", ("ParticleIDs",))
        z_nodes[n] = head["Redshift"]
        if cat is None or not len(cat["M"]):
            members = [m[:0] for m in members]
            continue
        group_of = np.full(int(dm["ParticleIDs"].max()) + 1, -1, dtype=np.int32)
        stop = cat["n_dm"].sum()
        group_of[dm["ParticleIDs"][:stop]] = np.repeat(np.arange(len(cat["M"]), dtype=np.int32), cat["n_dm"])
        start = np.concatenate([[0], np.cumsum(cat["n_dm"])])
        for i, ids in enumerate(members):
            found = group_of[ids[ids < len(group_of)]] if len(ids) else np.empty(0, dtype=np.int32)
            found = found[found >= 0]
            if not len(found):
                members[i] = ids[:0]
                continue
            prog = np.bincount(found).argmax()
            if cat["M"][prog] > 0:
                mass[i, n] = cat["M"][prog]
            members[i] = dm["ParticleIDs"][start[prog]:start[prog + 1]]

    z = np.append(np.arange(20.0, z_nodes[LAST] + 0.005, -0.001), z_nodes[LAST])
    hm = np.zeros((len(sel), len(z)))
    first = np.zeros(len(sel))
    typical = -0.2      # d log10 M / dz for a halo found at z = 7 only
    for i in range(len(sel)):
        k = np.flatnonzero(np.isfinite(mass[i]))
        zk, mk = z_nodes[k][::-1], np.log10(mass[i, k])[::-1]      # z increasing
        first[i] = zk[-1]
        slope = min((mk[-1] - mk[0]) / (zk[-1] - zk[0]), -0.05) if len(k) > 1 else typical
        hm[i] = 10 ** np.where(z <= zk[-1], np.interp(z, zk, mk), mk[-1] + slope * (z - zk[-1]))

    head, stars = snapshot(LAST, "PartType4", ("Coordinates", "Masses"))
    _, gas = snapshot(LAST, "PartType0", ("Coordinates", "Masses"))
    box = head["BoxSize"]
    sim = {}
    for name, part in (("stars", stars), ("gas", gas)):
        tree = cKDTree(np.mod(part["Coordinates"], box), boxsize=box)
        inside = tree.query_ball_point(np.mod(last["pos"][sel], box), last["R"][sel])
        sim[name] = np.array([part["Masses"][j].sum() for j in inside]) * 1e10 / H
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "haloes.npz", hm=hm, z=z, m0=mass[:, LAST], nodes=mass, z_nodes=z_nodes, first=first, sim_stars=sim["stars"],
             sim_gas=sim["gas"], particle=stars["Masses"].mean() * 1e10 / H)
    print(f"{len(sel)} haloes; first found at z (10, 50, 90 per cent): {np.round(np.percentile(first, [10, 50, 90]), 1)}")


def histories():
    d = np.load(ROOT / "haloes.npz")
    return d["hm"], d["z"], d["m0"]


def select(z_reion, gate):
    l.Z_REION = z_reion
    pe.histories = histories
    pe.RUNS = ROOT / f"z{z_reion:g}_{gate}"
    pe.EDIT = (lambda integ: setattr(integ, "can_form_stars", lw.gate(z_reion, 0.0))) if gate == "lw" else None


def run(job):
    z_reion, gate, chunk = job
    select(z_reion, gate)
    pe.run(rr.CASE + (chunk,))


def ashvini(z_reion, gate):
    """Results put back in the order of the haloes."""
    select(z_reion, gate)
    n = len(histories()[2])
    order = np.concatenate([np.arange(n)[c::pe.CHUNKS] for c in range(pe.CHUNKS)])
    r = pe.load(*rr.CASE)
    out = {}
    for k in ("stars", "gas"):
        out[k] = np.empty(n)
        out[k][order] = r[k]
    return out


def compare():
    d = np.load(ROOT / "haloes.npz")
    M, particle = d["m0"], float(d["particle"])
    edges = np.arange(7.0, 9.01, 0.5)
    bins = [(np.log10(M) >= a) & (np.log10(M) < a + 0.5) for a in edges[:-1]]
    centres = 10 ** (edges[:-1] + 0.25)
    rows = [("Arepo-Solas", d["sim_stars"], d["sim_gas"])]
    for case in CASES:
        r = ashvini(*case)
        rows.append((f"z_reion {case[0]:g}, {'fixed H2' if case[1] == 'h2' else 'Lyman-Werner'}", r["stars"], r["gas"]))
    print(f"haloes per bin {[int(b.sum()) for b in bins]}; one star particle = {particle:.0f} Msun")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    colours = ["k", "C0", "C1", "C3", "C0", "C1", "C3"]
    for (name, stars, gas), colour, i in zip(rows, colours, range(len(rows))):
        with_stars = [np.mean(stars[b] > 0.5) for b in bins]
        resolved = [np.mean(stars[b] >= 0.9 * particle) for b in bins]
        median = [np.median(stars[b][stars[b] >= 0.9 * particle]) if (stars[b] >= 0.9 * particle).sum() >= 5 else np.nan for b in bins]
        gas_kept = [np.median(gas[b] / (F_B * M[b])) for b in bins]
        print(f"\n{name}\n  any stars        {np.round(with_stars, 2)}\n  >= one particle  {np.round(resolved, 2)}\n  median M* (>= one particle)",
              ["%.1e" % m for m in median], f"\n  gas / (f_b M)    {np.round(gas_kept, 2)}")
        if i:
            both = (d["sim_stars"] > 0) & (stars >= 0.9 * particle)
            print(f"  same haloes: both resolved {both.sum()}, sim only {((d['sim_stars'] > 0) & ~both).sum()}, "
                  f"Ashvini only {((d['sim_stars'] == 0) & (stars >= 0.9 * particle)).sum()}; median log10(Ashvini/sim M*) where both "
                  f"{np.median(np.log10(stars[both] / d['sim_stars'][both])) if both.any() else np.nan:.2f}")
        for ax, y in zip(axes, (resolved, median, gas_kept)):
            ax.plot(centres, y, color=colour, ls="--" if "Lyman" in name else "-", marker=".", lw=2.5 if i == 0 else 1.2, label=name)
    axes[0].set(ylabel="fraction with at least one star particle of stars")
    axes[1].set(ylabel=r"median M$_*$ [M$_\odot$]", yscale="log")
    axes[2].set(ylabel=r"gas / (f$_b$ M$_{200}$)")
    for ax in axes:
        ax.set(xscale="log", xlabel=r"M$_{200}$ at z = 7 [M$_\odot$]")
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_calib.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_calib.png'}")


# Metals made per unit mass formed, and the fraction of that mass returned. Simulation: SN_MetalsLoss and SN_MassLoss of a
# star_feedback_tables.hdf5 (Z = 1e-4; the copy in arepo_solas-dust, assumed to be the one the run used) integrated over the
# Chabrier IMF as coded in star_particle.c, which jumps at 1 Msun (a continuous one gives 0.017 and 0.14). Ashvini: its
# metals.Z_yield + dust.dust_yield, nothing returned.
Y_SIM, R_SIM, Y_ASH, Z_SUN_SIM = 0.0242, 0.197, 0.064, 0.0127


def build_metals():
    """Metals in gas and stars inside R200 of each z = 7 halo of the simulation, and the box totals."""
    last = catalogue(LAST)
    sel = np.flatnonzero(last["M"] >= M_MIN)
    head, gas = snapshot(LAST, "PartType0", ("Coordinates", "Masses", "PassiveScalars"))
    _, stars = snapshot(LAST, "PartType4", ("Coordinates", "Masses", "Metallicity"))
    box = head["BoxSize"]
    parts = {"gas": (gas["Coordinates"], gas["Masses"] * gas["PassiveScalars"][:, 0]),
             "stars": (stars["Coordinates"], stars["Masses"] * stars["Metallicity"])}
    out = {}
    for name, (x, metals) in parts.items():
        tree = cKDTree(np.mod(x, box), boxsize=box)
        inside = tree.query_ball_point(np.mod(last["pos"][sel], box), last["R"][sel])
        out[name] = np.array([metals[j].sum(dtype=np.float64) for j in inside]) * 1e10 / H
        out[f"box_{name}"] = metals.sum(dtype=np.float64) * 1e10 / H
    out["box_formed"] = stars["Masses"].sum(dtype=np.float64) * 1e10 / H / (1 - R_SIM)
    np.savez(ROOT / "metals.npz", **out)


def compare_metals(z_reion=10.0, gate="h2"):
    if not (ROOT / "metals.npz").is_file():
        build_metals()
    d, s = np.load(ROOT / "haloes.npz"), np.load(ROOT / "metals.npz")
    print(f"simulation box: metals / mass formed = {(s['box_gas'] + s['box_stars']) / s['box_formed']:.4f} (table: {Y_SIM}); "
          f"share of the metals in stars {s['box_stars'] / (s['box_gas'] + s['box_stars']):.3f}")
    select(z_reion, gate)
    n = len(d["m0"])
    order = np.concatenate([np.arange(n)[c::pe.CHUNKS] for c in range(pe.CHUNKS)])
    r = pe.load(*rr.CASE)
    a = {}
    for k in ("stars", "gas", "stars_metals", "gas_metals", "dust"):
        a[k] = np.empty(n)
        a[k][order] = r[k]
    M, particle = d["m0"], float(d["particle"])
    sim = dict(formed=d["sim_stars"] / (1 - R_SIM), stars=d["sim_stars"], star_Z=s["stars"], gas=d["sim_gas"], gas_Z=s["gas"],
               all_Z=s["stars"] + s["gas"], y=Y_SIM)
    ash = dict(formed=a["stars"], stars=a["stars"], star_Z=a["stars_metals"], gas=a["gas"], gas_Z=a["gas_metals"] + a["dust"],
               all_Z=a["stars_metals"] + a["gas_metals"] + a["dust"], y=Y_ASH)
    both = (d["sim_stars"] > 0) & (a["stars"] >= 0.9 * particle)
    bins = [(np.log10(M) >= lo) & (np.log10(M) < lo + 0.5) for lo in (7.0, 7.5, 8.0, 8.5)]
    med = lambda x: round(float(np.median(x)), 4) if len(x) >= 5 else np.nan
    for label, group in (("haloes where each has stars", None), ("the same haloes, both with stars", both)):
        print(f"\n{label} (z_reion {z_reion:g}, {gate}); bins of 0.5 dex from 1e7")
        for name, q in (("simulation", sim), ("Ashvini", ash)):
            k = [b & (group if group is not None else q["stars"] >= 0.9 * particle) for b in bins]
            with np.errstate(divide="ignore", invalid="ignore"):
                zs, zg = q["star_Z"] / q["stars"], q["gas_Z"] / q["gas"]
                kept = q["all_Z"] / (q["y"] * q["formed"])
            print(f"  {name:11s} n {[int(i.sum()) for i in k]}\n     Z_star / Zsun   {[med(zs[i] / Z_SUN_SIM) for i in k]}"
                  f"\n     Z_star / yield  {[med(zs[i] / q['y']) for i in k]}\n     Z_gas / yield   {[med(zg[i] / q['y']) for i in k]}"
                  f"\n     metals kept inside R200 / made  {[med(kept[i]) for i in k]}")


def main():
    if "metals" in sys.argv[1:]:
        return compare_metals()
    if "plot" not in sys.argv[1:]:
        if not (ROOT / "haloes.npz").is_file():
            build()
        todo = []
        for z_reion, gate in CASES:
            select(z_reion, gate)
            pe.RUNS.mkdir(parents=True, exist_ok=True)
            todo += [(z_reion, gate, c) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(6, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    compare()


if __name__ == "__main__":
    main()
