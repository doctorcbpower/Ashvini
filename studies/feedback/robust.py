"""
Robustness of the dwarf results, scored as in sweep.py and detection.py. Built for two job arrays (ozstar/robust.sbatch).

    python -m studies.feedback.robust run test I [CPUS]    test I of TESTS, at the sweep's baseline parameters
    python -m studies.feedback.robust run lw SET [CPUS]    set SET of the sweep with a Lyman-Werner background
    python -m studies.feedback.robust collect              OUT/robust/tests.csv and lw.csv, from what is finished

TESTS changes one numerical choice at a time (the baseline itself is set 0 of the sweep):

    dt_double, dt_half, dt_quarter    longest substep 2, 0.5, 0.25 Myr (baseline 1), with the free-fall cap scaled alike
    supply                            UV suppression integrated through each substep, not taken at its start
    seed1, seed2, seed3               other random draws of the supernova progenitors, on the same merger trees

lw replaces the fixed H2 threshold with that of lw.py (no streaming) in both groups of runs, so m_h2 then has no effect. It
needs OUT/sweep/design.csv. Variation between merger trees is not tested: there are 100 saved histories per halo mass.
"""
import csv
import sys
import time
from multiprocessing import Pool

from . import detection
from . import lowmass as l
from . import lw
from . import photo_events as pe
from . import reion_range as rr
from . import sweep as s
from .common import OUT

ROOT = OUT / "robust"
MYR = 1.0e-3                       # Gyr
#          name: integrator attributes changed
TESTS = {"dt_double": {"sf_dt_max": 2.0 * MYR, "step_cap_factor": 0.2},
         "dt_half": {"sf_dt_max": 0.5 * MYR, "step_cap_factor": 0.05},
         "dt_quarter": {"sf_dt_max": 0.25 * MYR, "step_cap_factor": 0.025},
         "supply": {"integrated_supply": True},
         "seed1": {"seed": 1}, "seed2": {"seed": 2}, "seed3": {"seed": 3}}
BASE = {k: v[3] for k, v in s.PARAMS.items()}
_SELECT = s.select


def edit(changes):
    def apply(integ):
        for name, value in changes.items():
            setattr(integ, name, [*integ.seed, value] if name == "seed" else value)
    return apply


def point(kind, i):
    """Make sweep.select, and so sweep.score and detection.measure, read and write this variant's runs."""
    def select(_, group, p):
        _SELECT(i if kind == "lw" else 0, group, p)
        if kind == "lw":
            pe.RUNS = ROOT / "lw" / f"set{i:03d}" / group
            gate = lw.gate(l.Z_REION, 0.0)
            pe.EDIT = lambda integ: setattr(integ, "can_form_stars", gate)
        else:
            name = list(TESTS)[i]
            pe.RUNS = ROOT / name / group
            pe.EDIT = edit(TESTS[name])
    s.select = select


def parameters(kind, i):
    return s.read_design()[i] if kind == "lw" else BASE


def job(args):
    kind, i, group, chunk, p = args
    point(kind, i)
    s.select(i, group, p)
    pe.run(rr.CASE + (chunk,))


def run(kind, i, cpus):
    p = parameters(kind, i)
    point(kind, i)
    todo = []
    for group in ("z0", "z7"):
        s.select(i, group, p)
        pe.RUNS.mkdir(parents=True, exist_ok=True)
        todo += [(kind, i, group, c, p) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
    print(f"{kind} {i} {p}: {len(todo)} runs on {cpus} processes", flush=True)
    start = time.time()
    with Pool(cpus, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, todo))
    print(f"{kind} {i} done in {(time.time() - start) / 60:.1f} min", flush=True)


def scores(i, p):
    return {**s.score(i, p), **detection.measure(i, p)}


def write(name, rows):
    if not rows:
        print(f"{name}: nothing finished")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows: {ROOT / (name + '.csv')}")


def collect():
    s.select = _SELECT
    tests = [{"test": "baseline", **scores(0, BASE)}] if all(s.finished(0, g, BASE) for g in ("z0", "z7")) else []
    for i, name in enumerate(TESTS):
        point("test", i)
        if all(s.finished(i, g, BASE) for g in ("z0", "z7")):
            tests.append({"test": name, **scores(i, BASE)})
    write("tests", tests)
    rows = []
    for i, p in sorted(s.read_design().items()):
        point("lw", i)
        if all(s.finished(i, g, p) for g in ("z0", "z7")):
            rows.append({"set": i, **p, **scores(i, p)})
    write("lw", rows)


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "run" and a[1] in ("test", "lw"):
        run(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 9)
    elif a == ["collect"]:
        collect()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
