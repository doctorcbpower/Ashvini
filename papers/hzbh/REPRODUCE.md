# Reproducing the high-redshift black hole growth paper (hzbh)

The model is `ashvini/models/nuclear_reservoir.py`. A run is recorded by the shared machinery in `paper_drivers/`: a specification (JSON, in `specs/`), a clean committed tree, and a
manifest written next to the outputs. Outputs go under `$ASHVINI_OUTPUT_DIR` (default `~/Currentwork/Ashvini`), never into the repository. See `docs/HZBH_DRIVER.md` for the workflow.

## Environment

- Ashvini at the tagged commit named in the paper, installed with `pip install -e .[plots]`.
- foraois at the commit named in the run manifest, for PCH08 trees: set `FORAOIS_ROOT`.
- Trees are seeded (`seed0` + tree index in the specification) and stored with a SHA-256 in `--cache`; the Zhang & Hui sampler is not seed-reproducible, so those ensembles are
  archived rather than regenerated (`docs/PRODUCTION_PROVENANCE.md`).

## Runs recorded by the driver

| specification | purpose | command | writes |
|---|---|---|---|
| `specs/smoke_fixture_v2_revised.json` | critical seeds of the five fixture haloes, revised model (the test's reference) | `python -m papers.hzbh.run papers/hzbh/specs/smoke_fixture_v2_revised.json --outdir <out>` | `results.npz`, `summary.json`, `manifest.json` |
| `specs/smoke_fixture_v2_seed_at_start.json` | the same with the seed placed at the start | same | same |
| `specs/trajectories_fixture_1e10.json` | histories of the fixture haloes at their critical seed and at a fixed seed | same | `trajectories_critical.npz`, `trajectories_fixed.npz` |
| `specs/trajectories_pch08_z50_1e10.json` | 10 PCH08 haloes of 1e10 Msun at z = 5 from z = 50 | same, with `--cache <dir>` and `FORAOIS_ROOT` set | same |

| item | command | reads |
|---|---|---|
| trajectory figure | `python -m papers.hzbh.plots.trajectories <run directory>` | `trajectories_critical.npz`, `trajectories_fixed.npz` |
| check a run | `python -m paper_drivers.manifest verify <run directory>` | the run's `manifest.json` |

## Figures and tables made by the generation scripts (not yet moved into this directory)

These predate the driver. They still live in `scripts/paper_figures/`, are not recorded by a manifest, and are listed here so that nothing is lost. Which manuscript figure or table
each one produces has to be confirmed by the authors; the scripts' own docstrings are the source for the second column.

| script | what it makes | reads | writes |
|---|---|---|---|
| `gen_mvm_production.py` | frozen production ensemble | PCH08 trees (foraois) | `mvm_production_results.json` |
| `plot_mvm_fig1_boundary.py` | critical seed boundary against halo mass | `mvm_production_results.json` | `paper_figures/` |
| `plot_mvm_fig2_inverse.py` | M_BH / M_* at z = 5 for fixed seeds | same | same |
| `plot_mvm_fig3_hostbaryons.py` | M_BH / (f_b M_halo) against redshift for the critical seed | same | same |
| `gen_mvm_v2_production.py <mass index>`, then `merge_mvm_v2_production.py` | the five model variants on identical trees | stored trees | `mvm_v2/` |
| `gen_mvm_v2_delivery.py`, then `make_delivery_tables.py` | nuclear-delivery tables (growth map, reach) | stored production trees | LaTeX fragments |
| `gen_mvm_v2_ledger.py` | one-at-a-time sensitivity ledger | stored trees | `ledger/` |

Moving these into `specs/` and `plots/`, so that each is run through `run.py` and recorded, is the remaining step for this paper.

## Data

`data_manifest.json` is not yet written: `python scripts/archive_outputs.py hzbh <output subdirectories> --zenodo-doi <doi>` creates it from the archived outputs.
