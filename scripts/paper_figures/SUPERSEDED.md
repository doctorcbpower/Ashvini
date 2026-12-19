# Superseded and exploratory material in `scripts/paper_figures/`

Written 2026-09-21. The current paper uses the Minimal Viable Model (`ashvini/models/nuclear_reservoir.py`) and the frozen production ensemble (`output/mvm_production_results.json`); see `docs/PRODUCTION_PROVENANCE.md`. Everything listed here belongs to the earlier "Differential Growth" model (`ashvini/paper_reservoir.py`, `run_reservoir_paper`, `critical_seed_paper`) or was exploratory, and is **not used for any result, number or figure of the current paper**. Nothing has been moved or deleted, so existing paths and git history are unchanged; this file is the marker. Whether a file uses the old model was checked from its imports.

The old-model generators use the older tree ensembles (1000 trees at 25 masses), the compaction factor, the chi_crit cap and the energy-driven wind, none of which exist in the MVM. Their numbers must not be quoted.

## Removed

The generators, plots and controls of the pre-MVM manuscript draft (`gen_fig1` to `gen_fig5`, `plot_fig1` to `plot_fig5`, `gen_zseed_check`, `gen_compaction_sigmaj_check`, `control_fig_trajectories`, `paired_fig_trajectories_winds`, and the diagnostics `c17_smooth_assembly` and `mvm_compare`) were removed with the model they ran (`run_reservoir_paper`, `reservoir_stock_premvm`). They are in the git history, at the tag `before-restructure`.

## Not superseded

`gen_mvm_production.py`, `mvm_crib_numbers.py`, `plot_mvm_fig*.py`, `plot_c18_*.py`, `paper_style.py`, `foraois_paths.py`, `mnras_science.mplstyle`, `diagnostics/` and its logs.
