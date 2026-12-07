# Reading the reservoir model

The model is in two packages. `ashvini/processes/` holds the physics, one module per process, as pure functions with the equation in the docstring. `ashvini/reservoir/` holds the wiring: which reservoir each process reads from and writes to, and the order within a step. Read `reservoir/model.py` first (about 30 lines of loop), then follow each call into `stages.py` and from there into `processes/`.

## One step, in order

1. **Baryons arrive on the halo.** `stages.accrete` calls `processes.accretion`: the halo growth in the step (`halo_growth_this_step`), the cold-mode fraction (`cold_mode_fraction`, either the step at `M_hot` or Correa et al. 2018 from `hot_halo_correa18`), and the inflow `baryon_inflow_rate = zeta_UV zeta_cold f_b Mdot_halo`.
2. **The galaxy captures the part with low enough angular momentum.** `stages.capture_in_galaxy` calls `processes.angular_momentum`: `ln_median_j`, `ln_j_threshold` (circular-orbit threshold from the enclosed mass inside the galaxy radius, `halo_structure.galaxy_radius`) and `captured_fraction`. What is not captured is recorded as unavailable gas.
3. **Part of the galaxy gas reaches the nucleus.** `stages.transfer_to_nucleus` calls `angular_momentum.nuclear_transfer`, which keeps the history of each cohort of arrived gas (`state.Cohorts`).
4. **The gas is used, then winds remove gas.** `stages.advance_substep`, repeated `n_sub` times:
   - free-fall times from the enclosed mass: `processes.free_fall`;
   - black hole supply: `processes.black_holes` (`free_fall_supply` or `torque_supply_rate`), then the Eddington-limited growth `strict_eddington_step`;
   - star formation demand of each reservoir: `processes.star_formation`;
   - a reservoir that cannot meet its demands reduces all of them by the same factor: `processes.budget.sharing_factor`;
   - supernova and AGN winds from what was formed and accreted, taken from both gas reservoirs in proportion to their mass: `processes.feedback` (`sn_wind_mass`, `agn_wind_mass`, `take_from_gas`).

The order matters: the winds of a step are driven by the stars and black hole growth that the step achieved, so they come after the consumption, and every demand on a reservoir is met from its stock at the start of the sub-step.

## Units

The model works in CGS: masses in g, times in s, lengths in cm, rates in g/s and 1/s, velocities in cm/s. The inputs of a run
(halo masses in Msun, cosmic time in Gyr, `R_nuc_pc` in parsecs, the seed mass in Msun) are converted once in
`reservoir/world.py`, and the results are converted back in `reservoir/model.py` (`_summary`), so what `run` and
`run_reservoir_v2` return is in Msun, Gyr, Msun/Gyr and 1/Gyr as it has always been. The conversion factors are named in
`constants.py` (`Msun_g`, `Gyr_s`, `yr_s`, `pc_cm`, `Mpc_cm`). The torque-feeding fit is written in solar masses, so it converts
inside `black_holes.torque_supply_rate` and says so; `accretion` and `feedback` convert at the calls to the older helpers
(`uv_suppression_mass_only`, `zeta_correa18`, `mass_loading_factor`, `velocity_dispersion`) that still take Msun.
The new model agrees with the old Msun and Gyr loop to round-off (black hole and stellar masses to better than 1e-12), not bit for bit.

## Settings

Every switch and parameter is a field of `reservoir.config.ReservoirConfig`, grouped as `structure`, `accretion`, `star_formation`, `black_hole`, `feedback`, `cooling` and `numerics`. `ReservoirConfig.from_kwargs(...)` takes the flat names that `run_reservoir_v2` has always taken. `reservoir_stock_v2.run_reservoir_v2` is a thin wrapper over `reservoir.run` with the same signature, defaults and returned dictionary, so scripts and run specifications are unchanged.

## What was checked

`tests/test_reservoir_refactor.py` compares the new code with the original loop (kept in `ashvini/legacy/reservoir_stock_v2_loop.py` as the reference): every key of the returned dictionary is identical, bit for bit, for 15 combinations of switches and two seed masses with `n_sub = 1`. With `n_sub > 1` the results agree to 1e-12 (the cohorts are rescaled once per sub-step and not once per step), except that with `torque_unretained='return'` the original sub-stepped branch spread the returned gas over all cohorts and the single-step branch added it to the newest; the new code does the latter always, which changes the final black hole mass by at most 1.4e-5 (relative) on the fixture trees. The process functions are also tested against the frozen `reservoir_stock.py`, which is not modified.

## Not done yet

The one-zone model (`main.py`, `components/`) still has its own copies of inflow, star formation, winds and black hole growth. Moving it onto `processes/` needs a numerical comparison of the two where they overlap and is a separate step. The modules `paper_reservoir.py`, `hot_halo_correa18.py` and `black_holes_growth_slimdisk.py` are imported by `processes/` as they are; folding their contents into `processes/` is also separate.
