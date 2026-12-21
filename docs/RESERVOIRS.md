# The reservoir model: where things are

Physics is grouped by what it is, not by which paper used it.

| Layer | Where | What it holds |
|---|---|---|
| Processes | `ashvini/processes/` | One module per physical process, each a set of pure functions of arrays with its equation in the docstring: `accretion`, `halo_growth`, `halo_structure`, `reionization`, `angular_momentum`, `free_fall`, `star_formation`, `black_holes`, `feedback`, `cooling`, `budget`. |
| Models | `ashvini/models/` | A complete model is a short file that calls processes in order and says what is recorded. `nuclear_reservoir.py` is the galaxy and nuclear gas reservoirs fed by angular-momentum selection, with a growing black hole and its critical seed mass. |
| General chain | `components/`, `integrators/`, `chain.py`, `main.py` | The one-zone model: components, a process chain, and the grid and event time integrators. |
| Papers | `papers/<paper>/` | REPRODUCE.md, data manifest, run specifications, `run.py`, trees and plots. No physics. The run record (`paper_drivers/`) is shared by all papers. |

A process module never imports a model, and a model never carries a copy of a process. If a model needs a different equation, the
equation goes in the process module under a name that says how it differs, and the model chooses it with a setting.

## The nuclear reservoir model

Read `ashvini/models/nuclear_reservoir.py` from `run` downwards, with [`RESERVOIR_MODEL_MAP.md`](RESERVOIR_MODEL_MAP.md) beside it. Its settings are the
dictionary `PARAMETERS`; `run(..., **overrides)` changes any of them by name. `LEGACY` is the set of switches that gives the first version of
the model, with no nuclear dark matter, inflow from a tabulated growth rate, the Planck18 time and H(z), the black hole present from the first
node, and no cooling threshold. `run(..., **LEGACY)` reproduces the first version to round-off (about 1e-12 of each array's largest value).

## Earlier models

The first generation of the reservoir code (`reservoir_stock.py`, `reservoir_stock_premvm.py`, `paper_reservoir.py`) is not in the tree. What it contained
is where the layers above say it is: the halo growth rates in `processes/halo_growth.py`, the UV and cold/hot suppression in
`processes/reionization.py` and `processes/accretion.py`, the angular-momentum selection in `processes/angular_momentum.py`, and the model itself
in `models/nuclear_reservoir.py`. The earlier "Differential Growth" model (`run_reservoir_paper`) and the scripts of the pre-MVM manuscript draft
were removed with it; they are in the git history, at the tag `before-restructure`.

## Where to read more

* `docs/mvm_numerical_crib_sheet.md`, `docs/mvm_claim_map.md`: the numbers and claims of the paper and where they come from. They were written about the first generation and name its files.
* `MODELS.md`, section "Minimal Viable Model": the equations.
