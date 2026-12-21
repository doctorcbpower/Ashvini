# The record of a run: the shared machinery (`paper_drivers/`) and the hzbh paper (`papers/hzbh/`)

Purpose: every number in the paper can be traced to a run, and every run to the exact code and parameters that produced it.
Ashvini holds the physics; `paper_drivers/` (specification, provenance, manifest) is shared by every paper and only records what was called; `papers/hzbh/` holds the paper's specifications, `run.py`, tree handling and plots.

## Workflow

1. Write a run specification (`RunSpec`): the model function (`"module:function"`), overrides of its keyword arguments, and
   every other input the numbers depend on (halo masses, tree settings and seeds, grids, seed masses). Store it as JSON.
2. Commit. A production run refuses to start if anything under `ashvini/`, `paper_drivers/`, `papers/`, `paper_reservoir_params.yaml` or
   `run_params.yaml` (and, if `FORAOIS_ROOT` is set, foraois `src/` and `config/`) differs from the commit.
   `python -m paper_drivers.manifest check` says whether a run could start now.
3. Run inside the context manager:

       with Run(spec, outdir) as run:
           ... call Ashvini functions with run.resolved["model_kwargs"] ...
           run.add_output("results.npz")

   This creates `outdir/<run_id>/` with `spec_resolved.json` (every model keyword, defaults filled in) and `manifest.json`.
   The run id is `<name>_<UTC time>_<spec hash>_<commit>`, with `-dirty` appended if the tree was not clean.
4. Later: `python -m paper_drivers.manifest verify <run directory>` checks that the output files and the specification are
   still exactly what the manifest records.

## What the manifest holds

The resolved specification and its SHA-256; the commits of Ashvini and foraois and the dirty files (with hashes) if any;
SHA-256 of every `ashvini`, `paper_drivers` and `papers` source file imported during the run; Python, platform, thread settings and every
installed package version (with a hash of the list); command line, start and finish times; SHA-256 of each registered output.
`grade` is `production` only for a run requested as production from a clean tree; anything else is `exploratory`.

## Limits

* Seeds, tree settings and grids are recorded only if they are in the specification. Put them there.
* The record cannot show that two machines give the same floating-point numbers. That needs the same smoke run on both and a
  stated tolerance (a later step).
* The Zhang & Hui sampler is not seed-reproducible; use PCH08 trees (seeded) or store the tree files and their hashes.

## Tests

`tests/test_hzbh_provenance.py` (14 tests, about 2 s): spec resolution and hashing, rejection of misspelt keywords, the
dirty-tree rule, manifest contents, output verification, failed runs, no reuse of a run directory.

## What a model call goes through

A specification names `ashvini.models.nuclear_reservoir:run` and, for the critical seed, `ashvini.models.nuclear_reservoir:critical_seed`.
`model.py` is the whole model for this paper in one file: a plain dictionary `PARAMETERS` (every setting with its default and a
comment), then `run`, whose step loop calls the functions of `ashvini/processes/` in the order accretion, capture, nuclear
transfer, consumption and winds. Read it top to bottom; `docs/RESERVOIR_MODEL_MAP.md` lists which process function each line
calls. `run(..., **overrides)` takes any name in `PARAMETERS` and refuses others, and the specification stores the resolved
dictionary, so editing a default changes the hash.

* Units. Halo masses, seed masses, times and radii go in as Msun, Gyr and pc and results come back in Msun, Gyr, Msun/Gyr and
  1/Gyr. Inside `run` everything is CGS, converted once at the top and once at the bottom of the function.
* Constants all come from `ashvini/constants.py` (CODATA 2018 and IAU values). Changing one changes results, which is why the
  smoke reference below records the commit it was made with.
* One cosmology. `ashvini/cosmology.py` provides `MENON_POWER_2024` (H0 = 67.8, Omega_m = 0.308, used by the reservoir model and
  the trees) and `PLANCK18` (the astropy tables used by the one-zone model). Halo scales, cosmic time and H(z) in the AGN wind
  all use the one the run is given.
* The earlier implementations (the single-block wrapper `reservoir_stock_v2`, the configuration classes and the oracle loop) were
  removed once `model.py` reproduced them to the last bit for 15 combinations of switches at two seeds (checked on 2026-12-07;
  they remain in the git history before that commit). The frozen model and the legacy switches are still compared in
  `tests/test_reservoir_stock_v2.py`.

## Reference values

`tests/reference_outputs/hzbh_smoke_v2_revised.json` holds the critical seeds of the five fixture haloes made with the
specification `papers/hzbh/specs/smoke_fixture_v2_revised.json`; the test fails if the specification hash or the numbers change. It was
regenerated on 2026-12-07 after the constants were unified (the critical seeds moved by at most 3e-5, relative). Regenerate it
only for a deliberate change, and note the reason in the file.
