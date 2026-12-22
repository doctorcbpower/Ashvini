# Scripts

Studies and tools that are not part of the package. Run them from the repository root, e.g. `python scripts/resolution/resolution_bh_scan.py run`.
Paper reproduction is not here: see `papers/`.

| Where | What |
|---|---|
| `trees/` | Make merger-tree files: `build_trees_from_pymctrees` (from pymctrees), `downsample_trees` (a small copy for tests) |
| `shmr_z0/` | The z = 0 stellar-to-halo mass relation: the `shmr_z0_trees`, `shmr_z0_variants`, `shmr_z0_plot` runs (see `hpc/README_HPC.md`) and `shmr_dm_model_comparison` (CDM, WDM, FDM) |
| `parameter_space/` | Exploring and fitting the parameters: `space_common`, `space_eval`, `space_analyse`, `space_sequence` (docs/PARAMETER_SPACE_AUDIT.md), `fit_recovery`, `bh_knob_scan` (docs/FIT_AUDIT.md) |
| `resolution/` | Dependence on tree resolution, time step and suppression shape: `joint_resolution_convergence`, `resolution_timestep_sensitivity`, `resolution_bh_scan`, `zh_vs_pch08_mres_scan`, `formation_redshift_vs_resolution`, `reionization_gamma_omega_sensitivity` |
| `model_tests/` | Trials of changes to the physics: UV suppression (`uv_suppression_audit`), hot-mode floor, AGN energy switch, wind scaling, disc star formation and threshold, and the comparison with the nuclear reservoir model (`shmr_mvm_vs_general`); `plot_*` and `*_plot` draw them |
| `stellar_to_halo_mass_relation.py`, `shmr_z0_common.py` | Shared by several of the above |
| `archive_outputs.py` | Writes and verifies the data manifest of a paper's outputs (see `papers/README.md`) |
