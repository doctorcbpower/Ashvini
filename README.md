# **Ashvini** galaxy formation and evolution model

Repo for the **Ashvini** galaxy formation and evolution model, a lightweight Python package for simulating galaxy formation and evolution in a cosmological context.

The model works by balancing the mass fluxes between the baryonic components of galaxies -- gas, stars, dust, and (optionally) a central black hole -- along dark matter halo merger histories. Given a halo's merger history, **Ashvini** models:

1. Star formation rate
1. Gas mass and gas-phase metallicity
1. Stellar mass and stellar metallicity
1. Dust mass
1. Black hole mass (seeding + Eddington-limited growth + AGN feedback)

See [MODELS.md](MODELS.md) for the exact governing equations behind each of these and a full parameter reference (every `run_params.yaml` key, its default, and what it physically controls).

## Scope: what Ashvini is for

Ashvini is for testing a physical idea quickly, along dark matter merger trees, and for finding out which assumption the answer depends on. It is a step between a back-of-the-envelope estimate and a hydrodynamical simulation (Arepo Solas): its parameters (star formation efficiency, wind mass loading, supernova delay, seeding) mean the same as the simulation's sub-grid parameters, so a result here turns directly into "run this, and check this observable".

It is **not** a calibrated model that is tuned to fit observations, a full semi-analytic galaxy model with discs, molecular hydrogen and morphology (GRUMPY does that), or a population-synthesis and global-signal tool.

A new process is added only if (a) it can be stated in one physical sentence, (b) the sensitivity of the outputs to it has been measured and is not negligible, and (c) you can name the simulation output that would test it. Each process is an option, off by default, so the minimal model is always available as the baseline.

## Installation

Clone the repository and install it with its dependencies (Python >= 3.10):

```
git clone https://github.com/doctorcbpower/Ashvini.git
cd Ashvini
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # numpy, scipy, astropy, h5py, pyyaml, plus matplotlib, numba and pytest
```

`requirements-lock.txt` lists the exact versions the tests were last run with (`pip install -r requirements-lock.txt` first, to reproduce them).
Merger trees made on the fly need [foraois](https://github.com/doctorcbpower/foraois), installed from its own checkout (`pip install -e /path/to/foraois`) and
found by the scripts through `FORAOIS_ROOT`.

### Where results go

The repository holds source only. Scripts write their results and figures under `$ASHVINI_OUTPUT_DIR` (default `~/Currentwork/Ashvini`; see
`ashvini/paths.py`), and results worth keeping are archived and listed in `papers/<paper>/data_manifest.json`. See [papers/README.md](papers/README.md)
for how a paper's figures are rebuilt from a tagged commit.

## Usage

Configure a run by editing `run_params.yaml` (star formation efficiency, supernova feedback type/timing, reionization, metal yields, dust, black hole growth/seeding/AGN feedback -- see the comments in the file for each section), then run:

```
python3 run.py
```

This integrates every halo in the input merger-tree file and writes the results to an HDF5 file under `data/outputs/`.

### Input halo merger trees

**Ashvini** needs halo merger histories as input. You can download a merger tree file [here](https://drive.google.com/file/d/1eAiONNCOHSAw829n3zbR1izsIU6JNCO4/view?usp=sharing). This consists of merger histories of 100 haloes in each mass bin, where the bins are linearly distributed within $10^6\leq M_{\rm h}/M_\odot \leq 10^{11}$ at $z=5$.

Merger trees can also be generated directly with [foraois](https://github.com/doctorcbpower/foraois) and adapted to Ashvini's expected HDF5 layout with `scripts/trees/build_trees_from_foraois.py`:

```
pip install -e /path/to/foraois[camb]   # foraois is not an Ashvini dependency
python scripts/trees/build_trees_from_foraois.py \
    /path/to/foraois/config/planck2018.yml \
    data/inputs/merger_trees_foraois.h5 \
    --mass-bins 1e6 1e7 1e8 1e9 1e10 1e11 --n-halos 100 --z0 5.0 --z-max 20.0
```

See the script's docstring for the unit/ordering conversions it handles (foraois works in Msun/h and grows trees backward from z0; Ashvini expects plain Msun in forward chronological order).

Alternatively, `run()` can generate trees live -- no intermediate file -- by setting `basics.tree_source: foraois` in `run_params.yaml` instead of `file` (see the commented-out example in `run_params.yaml` for the full `basics.foraois` block: config path, halo count, z0/z_max/dz, mass resolution, backend, seed). Tree generation is fast enough that there's no caching -- every run regenerates the forest. For a forest you want to reuse across many `run_params.yaml` sweeps, build one offline instead with the script above and point `tree_file` at it.

## Learning the model

Start with [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md) and `notebooks/ashvini_tour.ipynb`: how the code is laid out, how to change a parameter, replace a piece of physics, follow individual supernovae, and how to check that a change is right. [docs/RESERVOIRS.md](docs/RESERVOIRS.md) says which modules are kept unchanged.

```python
from ashvini import utils
from ashvini.config import DEFAULT, override
from ashvini.main import run_forest, run_events

halo_mass, rate, z = utils.read_trees("tests/fixtures/merger_trees_fixture.h5", 1e10)
result = run_forest(halo_mass, rate, z, config=override(DEFAULT, **{"sf.efficiency": 0.03}))
```

## Package structure

| Module | Responsibility |
|---|---|
| `config.py`, `state.py`, `run_params.py` / `run_params.yaml` | `Config` (the parameter tree; `DEFAULT`, `override`, `validate`), `State` (the evolving arrays) and the dataclass-based loader |
| `constants.py`, `cosmology.py`, `utils.py`, `fiducial_parameters.py` | Physical constants (one value each), the cosmologies, merger-tree I/O with cosmic time/redshift interpolation, and the fiducial parameter set (`fiducial_parameters.yaml`) |
| `processes/` | Pure physics: functions of arrays and explicit parameters, no `Config`. `accretion`, `halo_growth`, `halo_structure`, `halo`, `reionization` (the equilibrium form and the rate-dependent correction), `angular_momentum`, `free_fall`, `star_formation`, `black_holes`, `feedback`, `cooling`, `budget`, `imf`, `stellar_lifetimes` (Ekstrom 2012, Georgy 2013), `hot_halo_correa18`, `spin` (BH spin to radiative efficiency) |
| `components/` | Config-bound objects, one piece of physics each: `star_formation`, `disc`, `inflow` (cosmological accretion with the UV suppression), `reionization`, `delay` (time between a star forming and exploding), `wind_model` (how much gas each supernova removes), `gas`, `chemistry`, `blackholes`, `black_hole_pznk11` (default seeding and Eddington-limited growth; `growth_model: "pznk11_freefall"`), `black_hole_slimdisk` (`growth_model: "hobbs_slimdisk"`; see MODELS.md), `ode` |
| `integrators/` | The two time integrators: `grid.py` (`GridIntegrator`: all haloes of a forest, step by step on the tree grid) and `events.py` (`EventIntegrator`: individual supernovae at the moment each explodes, with optional cooling threshold, delayed inflow, gas falling back, stored explosion energy, ...). `chain.py` holds `Chain`, `Process` and `Frame`: an ordered list of named physical processes run in turn on the quantities of one interval, which both integrators are; a process is replaced, inserted or removed by name (see [docs/PROCESS_CHAIN.md](docs/PROCESS_CHAIN.md)). `samplers.py` draws the supernovae of a stellar population, random or expected. |
| `models/` | Complete models, each a short file that orders the processes of `processes/`. `nuclear_reservoir.py`: galaxy and nuclear gas reservoirs fed by angular-momentum selection, a growing black hole, and its critical seed mass |
| `trees/` | Merger trees and halo histories: `foraois_adapter` (foraois <-> Ashvini tree-format conversion, shared by `scripts/trees/build_trees_from_foraois.py` and the live `tree_source: foraois` path), `pch08_main_branch`, `tree_sample`, `trajectory` (the halo history the event integrator follows) |
| `main.py` | Entry points: `run_forest()` (all haloes at once), `run_events()`, `run1()` (one halo), `run()` (CLI, reads or generates trees, writes HDF5) |
| `reference/` | `solve_ivp.py`: the grid model solved with scipy's `solve_ivp`, one halo and one step at a time; the slow independent check that the tests compare the closed-form integrators with. Not imported by the package |
| `interface/` | The user-facing interface (see [docs/INTERFACE_DESIGN.md](docs/INTERFACE_DESIGN.md)): `model` (a set-up with some knobs left free), `parameters` (the registry of knobs), `presets` and `configure` (parameter sets and overrides), `relation` (one quantity against another for a tree sample) and `fit` (likelihood against observed relations) |
| `analysis/` | `critical_seed.py`: general-purpose bisection for the black-hole seed mass at which strict Eddington-limited growth reaches a target overmassiveness (`M_BH(z_anchor) = f_bh*M_star(z_anchor)`), against `main.run_forest()`; vectorised across an ensemble of haloes/trees, one independent bisection per halo. `seed_mass_function.py`: converts a critical-seed-mass boundary curve into predicted boosted-fractions for standard seed-formation channels |

## Studies

[studies/](studies/README.md) holds questions asked of the model (feedback against the stellar-to-halo mass relation, black hole
winds, delay and reionisation), as opposed to `papers/`, which reproduces published results.

## Reproducing figures

`scripts/shmr_z0/shmr_dm_model_comparison.py` generates the `foraois` software-release
paper's `ashvini_shmr_dm_models` figure (the $z=0$ stellar-to-halo mass
relation for CDM/WDM/FDM) -- Ashvini's own contribution to that paper, run
against `foraois`-generated trees via `foraois_adapter.build_forest_live`
(an editable install of `foraois`, not `foraois`). SIDM is not included:
`foraois` has no collapse barrier implemented, or even scoped, for it.

```
python scripts/shmr_z0/shmr_dm_model_comparison.py
```

Uses `dz=0.01`, `M_res=1e-5*M0`, `z_max=30` -- not arbitrary choices, see
`docs/RESOLUTION_CONVERGENCE.md` for the dedicated convergence study
behind them (and why `foraois`'s own default `dz`/`M_res`/`z_max` values
are *not* adequate for a low-halo-mass SHMR). That investigation's own
supporting scripts are also here, each independently runnable and each
producing the diagnostic figure `docs/RESOLUTION_CONVERGENCE.md` walks
through:

| Script | Produces |
|---|---|
| `scripts/stellar_to_halo_mass_relation.py` | The base SHMR (single dark-matter model), with `--`-free BH-growth-on/off and UVB/reionization-on/off toggles baked in as script constants -- the exploratory precursor to `shmr_dm_model_comparison.py` above |
| `scripts/resolution/resolution_timestep_sensitivity.py` | One-parameter-at-a-time `dz`/`M_res` sensitivity scan (superseded by the joint scan below, kept for the record of how the `dz`-vs-`M_res` confound was first found) |
| `scripts/resolution/joint_resolution_convergence.py` | The joint `dz` x `M_res` grid that resolved that confound |
| `scripts/resolution/formation_redshift_vs_resolution.py` | Halo formation-redshift vs. `M_res`, used to rule out a `z_max`-truncation artifact as the explanation for `M_star`'s continued growth with finer `M_res` |
| `scripts/resolution/zh_vs_pch08_mres_scan.py` | Same baryonic model on PCH08 and Zhang-Hui trees over `M_res/M0` = 1e-2 to 1e-5; shows the `M_res` trend in `M_star` comes from PCH08 at small `M_res/M0`, not from Ashvini |
| `scripts/resolution/reionization_gamma_omega_sensitivity.py` | Sensitivity of the low-mass SHMR to the Okamoto et al. (2008) reionization-suppression shape parameters (`gamma`, `omega`) -- a separate question from the `dz`/`M_res` convergence study above |

None of these six scripts are used by the paper directly (only
`shmr_dm_model_comparison.py` is); they're the reproducibility trail for
*why* that script's settings are what they are.

## The nuclear reservoir model

`ashvini/models/nuclear_reservoir.py` implements the model of the paper "Critical seed masses for massive black holes in the early Universe": halo supply, the angular-momentum criterion for delivering galaxy gas to a nuclear reservoir, coupled black-hole and star-formation sinks with stellar and AGN feedback, and the critical-seed diagnostic. It is one loop over the functions of `ashvini/processes/`; read `run` from top to bottom. Its settings are the dictionary `PARAMETERS` in that file. `LEGACY` is the set of switches that gives the first version of the model (the one the paper's production calculation used); the defaults are the revised model. Its equations are summarised in [`MODELS.md`](MODELS.md).

The paper's production run is in `papers/hzbh/scripts/output/mvm_production_results.json`.

Two limitations to know about:

* **Timestep compliance of the production trees.** The Zhang and Hui builder registers at most one split per step, and `dz = 0.05` at `M_res = 1e4 Msun` is far outside the practical single-split criterion (expected splits per step of about 0.1 or less; `foraois` `docs/PCH08_HIGH_Z_DIAGNOSTIC.md`). The trees are therefore not timestep-converged, and the effect on the black-hole calculation has not been quantified. The manuscript states this.
* **Path dependency.** The scripts under `papers/hzbh/scripts/` (production generator and diagnostics) need the environment variable `FORAOIS_ROOT`, the directory of a `foraois` checkout containing `src/` and `config/`.

What is what under `papers/hzbh/scripts/`:

| Kind | Where |
|---|---|
| Production output and the figures derived from it | `output/mvm_production_results.json`, `plot_mvm_fig1_boundary.py`, `plot_mvm_fig2_inverse.py`, `plot_mvm_fig3_hostbaryons.py`, `mvm_crib_numbers.py` |
| Diagnostics and stress tests behind the manuscript (own tree ensembles; the logs are the record) | `diagnostics/` (see its `README.md`), `diagnostics/logs/`; `plot_c18_*.py` |
| Superseded exploratory and earlier-manuscript material | listed in `papers/hzbh/scripts/SUPERSEDED.md`; kept for the record, not used for any result of the current paper |

Numbers, claims and their sources are organised in `docs/mvm_numerical_crib_sheet.md` and `docs/mvm_claim_map.md`. Run the tests with `python -m pytest tests`.

## Interactive exploration

`notebooks/foraois_ashvini_demo.ipynb` demonstrates the live foraois hook end to end:

1. Generates trees for a few z=5 mass bins and runs Ashvini under delayed vs. instantaneous supernova feedback (default parameters otherwise) -- the bursty, oscillatory gas-mass signature delayed feedback is meant to produce (and its absence under instantaneous feedback) is directly visible, most strongly at the low-mass end.
2. Verifies BH growth and feedback directly: seeding events, the Eddington-limited growth cap (`black_holes.eddington_multiplier`), and a sanity check that growth never exceeds it.
3. Samples a much wider, denser mass range (24 log-spaced points, 1e7-1e11 Msun) and compares stellar/gas mass growth with vs. without BH growth and feedback (seeding disabled entirely) -- the same competitive-gas-budget mechanism `tests/test_bh_growth_feedback.py` checks as a unit test.
4. Shows how to systematically swap the underlying dark matter model (CDM/WDM/FDM/FDM+sharp-k, by pointing `FORAOIS_CONFIG` at a different foraois config file), with a worked CDM-vs-FDM comparison.

Open it with `jupyter notebook notebooks/foraois_ashvini_demo.ipynb` after `pip install -e /path/to/foraois[camb] jupyter`.

### Numerical scheme

`run1()`/`run_forest()` integrate the five baryonic ODEs (gas mass, gas metals, stellar mass, stellar metals, dust mass) and the BH-mass ODE using closed-form/quadrature updates rather than `scipy.integrate.solve_ivp`, and vectorise the integration across every halo in a forest simultaneously (they all share the same redshift grid). `run1_scalar()` retains the original per-halo, per-timestep `solve_ivp` integration as a trusted reference for validating the fast path -- see the module-level comments in `main.py` for the numerical details, and `tests/test_run1.py` for the cross-validation.

## Testing

```
pip install -r requirements-dev.txt
pytest tests/            # about five minutes
pytest tests/ --stochocc   # also reruns Stochastic_Occupation live (needs it next to this repository, or STOCHOCC_SRC)
```

The suite runs against a small downsampled merger-tree fixture (`tests/fixtures/merger_trees_fixture.h5`, regenerated with `scripts/trees/downsample_trees.py`) and checks output shapes/validity, a pinned reference baseline, agreement between the vectorised and reference integrators, and BH seeding/growth invariants. `test_run_params.py` and `test_run_tree_source.py` cover the `tree_source: foraois` config parsing (including a regression test for `run_params.yaml`'s bare-exponent-number YAML gotcha, e.g. `1e10` parsing as a string) and a full live-generation `run()` smoke test; both are skipped if foraois isn't installed. `test_bh_growth_feedback.py` covers BH accretion as a genuine gas-mass sink (competing with star formation for the same budget), the Eddington-growth multiplier, and the (optionally delayed) AGN wind term.

## Citation

For more information about the model, please refer to (and kindly cite!) the following publications:

1. Menon & Power 2024, **On bursty star formation during cosmological reionisation – how does it influence the baryon mass content of dark matter halos?**, _Publications of the Astronomical Society of Australia_, 41, id.e049, 11 pp. [DOI: 10.1017/pasa.2024.39](https://ui.adsabs.harvard.edu/abs/2024PASA...41...49M/abstract)
1. Menon, Balu & Power 2026, **On bursty star formation during cosmological reionisation – influence on the metal and dust content of low-mass galaxies**, _Publications of the Astronomical Society of Australia_, 43, e050. [DOI: 10.1017/pasa.2026.10182](https://doi.org/10.1017/pasa.2026.10182)

## Papers that use Ashvini

* Menon, Balu & Power 2026, [On bursty star formation during cosmological reionisation – influence on the metal and dust content of low-mass galaxies](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/on-bursty-star-formation-during-cosmological-reionisation-influence-on-the-metal-and-dust-content-of-lowmass-galaxies/D34F378B20BC3EC624A5F43F0E2BE016), _PASA_, 43, e050.
* Power & Balu 2027, [foraois: Fast, flexible extended Press–Schechter merger trees with a general first-crossing solver](https://www.sciencedirect.com/science/article/pii/S2213133726001563), _Astronomy and Computing_, 58, 101214.
* Power & Balu 2026, [Discrete Supernovae and the Limits of Continuous Models in Low-Mass Dark Matter Halos](https://arxiv.org/abs/2611.15335), arXiv:2611.15335.
