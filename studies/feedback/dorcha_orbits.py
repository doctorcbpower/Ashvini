"""
Orbit file, with infall times, for the satellites of any z = 0 host in a SubFind tree file, made with analysistools.orbits
(github.com/doctorcbpower/AnalysisTools; install it, or put its checkout on PYTHONPATH).

    python -m studies.feedback.dorcha_orbits TREE                 list the most massive hosts
    python -m studies.feedback.dorcha_orbits TREE RANK [NAME]     OUT/dorcha/orbits/NAME_hostRANK.h5 (NAME: default "dorcha")

The settings are those of scripts/dorcha_orbits/01_track_host.py there, which does this for the most massive host only: the
members of the host's z = 0 FOF group are followed, and infall is the first crossing of its R200c. RANK counts central
subhaloes by mass, 0 the largest. The tree conventions (comoving Mpc/h, physical km/s, 1e10 Msun/h) are those of DORCHA; h is
read from the file. Also stored: host_M200_msun, for studies.feedback.dorcha.histories.
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from .common import OUT


POINTERS = ("TreeMainProgenitor", "TreeFirstHaloInFOFgroup", "TreeNextHaloInFOFgroup", "TreeFirstProgenitor",
            "TreeNextProgenitor")


def globalise(data, offset):
    """The tree file's pointers count from the start of each tree; older versions of analysistools' SubFind reader used them
    as positions in the whole file, which is right for the first tree only. Add each halo's tree offset (-1 is left)."""
    for name in POINTERS:
        local = getattr(data, name, None)
        if local is not None:
            setattr(data, name, np.where(local >= 0, local + offset, local))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from analysistools.merger_tree_tools import MergerTreeTools
    from analysistools.orbits import FlatLCDM, OrbitConfig, OrbitTracker, TrackUnits, tree_nfw_potential

    start = time.time()
    tree = Path(sys.argv[1]).expanduser()
    mt = MergerTreeTools(str(tree), "SubFind", comoving=True, little_h=True, native_includes_h=True, native_is_comoving=True)
    d = mt.data
    with h5py.File(tree) as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        if not getattr(d, "global_pointers", False):          # an analysistools without that correction
            globalise(d, f["TreeTable/StartOffset"][:][f["TreeHalos/TreeID"][:]])
    snap, first = np.asarray(d.SnapNum), np.asarray(d.TreeFirstHaloInFOFgroup)
    last = int(snap.max())
    centrals = np.flatnonzero((snap == last) & (first == np.arange(snap.size)))
    centrals = centrals[np.argsort(np.asarray(d.SubhaloMass)[centrals])[::-1]]
    m200 = np.asarray(d.GrpM200)[centrals] * 1e10 / h
    if len(sys.argv) < 3:
        for rank in range(min(10, len(centrals))):
            n = len(mt.get_group_members(int(d.GrpNr[centrals[rank]]), last))
            print(f"host {rank}: M200c = {m200[rank]:.2e} Msun, {n} satellites in its FOF group")
        return

    rank, name = int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "dorcha"
    i = centrals[rank]
    host = mt.get_track(int(d.SubhaloNr[i]), last)
    members = mt.get_group_members(int(d.GrpNr[i]), last)
    print(f"host {rank}: M200c = {m200[rank]:.2e} Msun, {len(members)} satellites", flush=True)
    cosmology = FlatLCDM.from_tree(mt)
    units = TrackUnits(comoving=True, little_h=True, h=h, length_kpc=1000.0, mass_msun=1e10, velocity="physical")
    potential = tree_nfw_potential(host, cosmology, units, radius_key="R200c_from_M200")
    tracker = OrbitTracker(cosmology, units, OrbitConfig(radius_key="R200c_from_M200"), potential=potential, boxsize=mt.BoxSize)
    catalogue = tracker.run([mt.get_track(int(m), last) for m in members], host, ids=[int(m) for m in members])

    path = OUT / "dorcha" / "orbits" / f"{name}_host{rank}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_hdf5(str(path))
    with h5py.File(path, "a") as f:
        f.attrs["host_M200_msun"] = m200[rank]
        f.attrs["tree_file"] = str(tree)
    print(f"saved {path} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
