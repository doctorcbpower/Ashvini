"""
The reservoir model of black hole and galaxy growth.

    from ashvini.reservoir import ReservoirConfig, run, critical_seed

    cfg = ReservoirConfig.from_kwargs(hot_halo="correa18", n_sub=4)       # any setting not given keeps its default
    result = run(halo_mass, redshift, seed_mass, cfg)

Where to look
    config.py         every switch and parameter, grouped by the physics they control
    model.py          ``run``: the loop over time steps, which only calls the stages in order
    stages.py         the stages of a step: accrete, capture in the galaxy, transfer to the nucleus, use the gas and feed back
    state.py          what is recorded (History), the memory of arrived gas (Cohorts) and the running totals
    world.py          what is fixed for a run: halo histories, cosmology, derived constants
    cosmology.py      the flat LCDM cosmology, the time grid and the tree interpolation
    critical_seed.py  the critical seed mass by bisection
The physics itself is in ``ashvini.processes``, one module per process.
"""
from .config import ReservoirConfig
from .cosmology import PaperCosmology, interpolate_tree_onto_grid, uniform_time_grid
from .critical_seed import critical_seed, single_crossing_report, target_residual
from .model import run

__all__ = ["ReservoirConfig", "PaperCosmology", "run", "critical_seed", "single_crossing_report", "target_residual",
           "uniform_time_grid", "interpolate_tree_onto_grid"]
