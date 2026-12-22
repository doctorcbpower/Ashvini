# Reproducing the Stochastic_Occupation paper (Power & Balu, low-mass halo discreteness)

The paper's published numbers were made by the stochocc engine in the paper repository
(`github.com/doctorcbpower/Stochastic_Occupation`; its own map of figures and tables is `docs/manuscript_reproduction.md` there). This directory records, for each result set,
which engine makes it, how to regenerate it, and whether Ashvini's event integrator reproduces it. The driver is `papers/stochocc/`.

Status: "engine" is who makes the published numbers today. "parity" is `verified` when the Ashvini result is inside the gates of `verify_panel.py` against stochocc, `partial` when
some configurations were compared, `none` when Ashvini has no equivalent yet. Revision results (the referee's additions) are made with Ashvini and are added as further rows.

## Result sets

| id | manuscript | engine | parity | command (run from the stochocc repository) | reads | note |
|---|---|---|---|---|---|---|
| `P1_main` | Fig. 1, Fig. 2, Table 2, Sec. 4.1 | stochocc | partial | `python analysis/prod.py main <shard> <nshards>` | `results/P1_main` | Atomic-gate production set. Ashvini reproduces the presets main_Z014, scan_kroupa, scan_chabrier, scan_salp_nuK, scan_wind0.5, scan_wind2.0, scan_rei8, scan_rei6 and main_texp (docs/STOCHOCC_PARITY.md). The stored P1 results reproduce bit for bit under stochocc's start-of-substep supply rule. Needs: authors' decision that history 4018 (gate knife edge) does not block 'verified'. |
| `P1_variants` | Fig. 2, Table 2 | stochocc | partial | `python analysis/prod.py <preset> <shard> <nshards>` | `results/P1_clipoff, results/P1_linear, results/P1_scan_kscale{2,4,8}` | Implemented in Ashvini as events.clip_reservoir (clipoff), events.linear_signed (linear) and sn.event_size_factor with sn.E_SN_erg (kscale). clipoff and scan_kscale{2,4,8} agree within sampling error on 16 histories once 4018 is set aside, and linear agrees at eps 0.1. At eps 0.5 linear is weakly tested (errors 4-12 points), and on history 4009 its smooth control is 5% high; the cause is not found. Needs: linear on history 4009: stochocc side (submit_presets_p1.sbatch, task 85); linear control at eps 0.5. |
| `panel_hpc2` | Fig. 3, Table 3, Table 4, Table 5, Sec. 4.2, Sec. 4.3, Sec. 4.4 | stochocc | verified | `PANEL_MFACTOR=1.4663 PANEL_OUT=results_hpc2 python analysis/panel_run.py <shard> <nshards> 48 8 17` | `results_hpc2` | 14 configurations, H2 and HI gates. Verified on the 48-tree Ashvini panel (7 configurations per gate), which uses the same trees and configurations but 16 masses per redshift against the published 17. |
| `panel_coupling` | Fig. 3, Table 3, Sec. 4.3 | stochocc | verified | `PANEL_SET=coupling PANEL_MFACTOR=1.4663 PANEL_OUT=results_coupling python analysis/panel_run.py <shard> <nshards> 24 8 17` | `results_coupling` | Couplings 0.05, 0.3 and the mass-dependent coupling cut-off. Verified on the 48-tree panel, not on the published 24-tree set. |
| `panel_momentum` | Table 4, Sec. 4.4 | stochocc | verified | `PANEL_SET=momentum PANEL_OUT=results_mom python analysis/panel_run.py <shard> <nshards> 12 6 8` | `results_mom` | Verified on the 48-tree panel (H2_mom, HI_mom); the published momentum set uses a smaller grid (12 trees, 6 realisations), which was not run. |
| `panel_metals` | Sec. 4.5, Table 6 | stochocc | verified | `PANEL_SET=metals PANEL_MFACTOR=1.4663 PANEL_OUT=results_metals python analysis/panel_run.py <shard> <nshards> 24 8 17` | `results_metals, results_zig2e5` | Metal retention variants. Ashvini's stellar metallicity agrees with stochocc's to 0.15% in the median; the heavy-tailed fZ100fast control differs by up to 31% on one tree (H2_fZ100fast), unexplained. Verified on the 48-tree panel, not on the published tree set. |
| `event_collapse` | Fig. 4, Sec. 4.3 | stochocc | none | `python analysis/event_collapse.py <shard> <nshards>` | `results_evt` | Needs: event-level outputs (N_act). |
| `ablation` | Sec. 5.4 | stochocc | none | `python analysis/ablation_ladder.py <shard> <nshards>` | `results_abl` | Needs: ablation switches. |
| `toy` | Sec. 5.1 | stochocc | none | `python analysis/toy_model.py results_toy toy` | `results_toy` | Needs: constant-supply toy reservoir. |
| `occupation_shmr` | Sec. 4.4, Table 6 | stochocc | none | `analysis/occupation_run.py, shmr_run.py, mgate_run.py` | `results/OCC, OCCV, SHMR, MGATE, CHEMSHMR` | Needs: occupation, scatter and SHMR outputs. |
| `tree_tests` | Sec. 2.1 | stochocc | none | `analysis/zh_run.py, mres_test.py, median_track_run.py` | `results/ZH, MRES, BDTRACK` | Needs: Zhang & Hui tree adapter. |

## Verifying that Ashvini reproduces stochocc

Every comparison is a specification in `specs/`; `python -m papers.stochocc.run SPEC --list` prints its tasks and `--task I` runs one (both sides with `--side both`, which needs
`--stochocc-root`). Everything is seeded: a cell's realisations take their seeds from the cell, so a task can be rerun alone and gives the same numbers.

| specification | what it compares | tasks | writes (under `--outdir`) |
|---|---|---|---|
| `specs/panel_native.json` | the 48-tree panel (z_obs 15, 10, 5; masses 5e5 x 1.4663^k; tree seeds 10000+i), 27 configurations, the tree's own nodes, 8 realisations per cell | 48, one per tree | `A_<tree>.json`, `S_<tree>.json` |
| `specs/presets_eps05.json` | the production presets `main_Z014`, `scan_kroupa`, `scan_chabrier`, `scan_salp_nuK`, `scan_wind{0.5,2.0}`, `scan_rei{8,6}` at eps_fb = 0.5, 16 histories, 100 realisations | 128 | `A_<preset>_<history>.json`, `S_...` |
| `specs/presets_p1.json` | `main_texp`, `clipoff`, `scan_kscale{2,4,8}` at eps 0.5 and `linear` at eps 0.5 and 0.1 | 86 | same |

| step | command | writes |
|---|---|---|
| tree histories | `python papers/stochocc/parity/dump_panel_histories.py --native` (in the stochocc environment); `dump_histories.py` for the production histories | `panel_histories_native.npz`, `histories.npz` |
| one task | `python -m papers.stochocc.run papers/stochocc/specs/panel_native.json --task 0 --root <dir> --side both --stochocc-root <dir>` | one A and one S file |
| cluster | `sbatch --array=0-47 papers/stochocc/parity/ozstar/submit_panel.sbatch` (and `submit_presets.sbatch`, `submit_presets_p1.sbatch`) | as above |
| gates | `python -m papers.stochocc.parity.verify_panel <results dir>` | prints the table, exits 1 on a failure |

The preset comparisons are summarised by `parity/summarise.py` and the results are in `docs/STOCHOCC_PARITY.md`.

## Environment

- Ashvini at the tagged commit named in the paper, installed with `pip install -e .[plots]`; stochocc at the commit in its `hpc/foraois_commit.txt`; foraois at the commit it names.
- Stellar lifetime tables: set `DATA_DIR` to stochocc's `data/stellar_lifetimes`, or let the code download them (Ekstrom+12, Georgy+13, CDS).
- Outputs go under `$ASHVINI_OUTPUT_DIR` (default `~/Currentwork/Ashvini`), never into the repository.

## Data

`data_manifest.json` lists the panel results (`results_panel_native/`) with sizes and SHA-256. Check a downloaded copy with
`python scripts/archive_outputs.py --verify stochocc <dir>`. The Zenodo DOI is not yet assigned.
