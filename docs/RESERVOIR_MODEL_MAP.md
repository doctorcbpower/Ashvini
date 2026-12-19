# Reading the reservoir model

The physics is in `ashvini/processes/`, one module per process, as pure functions with the equation in the docstring. The order in which they are called, and which reservoir each reads from and writes to, is in one file for each paper: for the black hole growth paper, `ashvini/models/nuclear_reservoir.py`. A new idea is a new driver, with new process functions where the physics is new.

## One step, in order

1. **Baryons arrive on the halo.** the accretion block of `run` calls `processes.accretion`: the halo growth in the step (`halo_growth_this_step`), the cold-mode fraction (`cold_mode_fraction`, either the step at `M_hot` or Correa et al. 2018 from `hot_halo_correa18`), and the inflow `baryon_inflow_rate = zeta_UV zeta_cold f_b Mdot_halo`.
2. **The galaxy captures the part with low enough angular momentum.** the capture block calls `processes.angular_momentum`: `ln_median_j`, `ln_j_threshold` (circular-orbit threshold from the enclosed mass inside the galaxy radius, `halo_structure.galaxy_radius`) and `captured_fraction`. What is not captured is recorded as unavailable gas.
3. **Part of the galaxy gas reaches the nucleus.** the nuclear-transfer block calls `angular_momentum.nuclear_transfer`, which keeps the history of each cohort of arrived gas (the `c_*` arrays in `run`).
4. **The gas is used, then winds remove gas.** the consumption block, repeated `n_sub` times:
   - free-fall times from the enclosed mass: `processes.free_fall`;
   - black hole supply: `processes.black_holes` (`free_fall_supply` or `torque_supply_rate`), then the Eddington-limited growth `strict_eddington_step`;
   - star formation demand of each reservoir: `processes.star_formation`;
   - a reservoir that cannot meet its demands reduces all of them by the same factor: `processes.budget.sharing_factor`;
   - supernova and AGN winds from what was formed and accreted, taken from both gas reservoirs in proportion to their mass: `processes.feedback` (`sn_wind_mass`, `agn_wind_mass`, `take_from_gas`).

The order matters: the winds of a step are driven by the stars and black hole growth that the step achieved, so they come after the consumption, and every demand on a reservoir is met from its stock at the start of the sub-step.

## Cooling threshold

By default (`cooling_T_vir_K = 1e4`) a halo whose virial temperature is below 1e4 K still receives gas, which is captured and transferred as usual, but forms no stars and feeds no black hole; the gas is kept and used once the halo can cool. `cooling_T_vir_K=None` (with `cooling_mass` and `reionised_below_z` also None) removes the threshold, which is how the model behaved until 2026-12-07. `cooling_mass` replaces the temperature condition, and `reionised_below_z` adds the further condition T_vir >= `cooling_T_vir_reionised_K` below that redshift.

## When the black hole seed is planted

`seed_trigger` sets it. The default, `'first_nuclear_stars'`, plants the seed (mass `seed_mass`) at the start of the first step after the nuclear region has formed stars, halo by halo; before then there is no black hole and no AGN wind. `'redshift'` plants it at `seed_redshift`, and `'start'` puts it in the first node, which is how the model behaved until 2026-12-07 (`tests/reference_outputs/hzbh_smoke_v2_seed_at_start.json` holds those critical seeds). `z_seed_planted` in the results records the redshift of planting per halo.

## Hot halo reservoir

With `hot_reservoir=None` (the default, the reproduced model) the cold-mode factor multiplies the inflow and the share that is not cold never arrives. With `hot_reservoir='fraction'` or `'cooling_time'` the whole inflow arrives on the halo: the cold fraction (the `'step'` form in halo mass) goes straight to the galaxy, the remainder is stored as hot gas (`gas_hot`), and the hot gas reaches the galaxy by cooling, `M_hot (1 - exp(-dt/t))` per step (`processes.cooling.cooled_mass`). `'fraction'` uses t = t_dyn / `eta_cool` with t_dyn = R_vir / V_vir; `'cooling_time'` uses t = max(t_cool, t_dyn), with t_cool the thermal energy over the cooling rate of uniform gas at T_vir (`hot_gas_cooling_time`, using the rough CIE fit of `hot_halo_correa18` and the metallicity `Z_hot`). Hot gas takes part in the baryon budget and is not removed by the winds. It changes the results, so it is a separate configuration.

## Units

The model works in CGS: masses in g, times in s, lengths in cm, rates in g/s and 1/s, velocities in cm/s. The inputs of a run
(halo masses in Msun, cosmic time in Gyr, `R_nuc_pc` in parsecs, the seed mass in Msun) are converted once at
the top of `run`, and the results are converted back at its end, so what `run` returns is in Msun, Gyr, Msun/Gyr and 1/Gyr as it has always been. The conversion factors are named in
`constants.py` (`Msun_g`, `Gyr_s`, `yr_s`, `pc_cm`, `Mpc_cm`). The torque-feeding fit is written in solar masses, so it converts
inside `black_holes.torque_supply_rate` and says so; `accretion` and `feedback` convert at the calls to the older helpers
(`uv_suppression_mass_only`, `zeta_correa18`, `mass_loading_factor`, `velocity_dispersion`) that still take Msun.
The new model agrees with the old Msun and Gyr loop to round-off (black hole and stellar masses to better than 1e-12), not bit for bit.

## Settings

Every switch and parameter is a key of the dictionary `PARAMETERS` in `model.py`, with its default and a comment. `run(halo_mass, redshift, seed_mass, **overrides)` changes any of them by name, checks the values and refuses unknown names.

## What was checked

`ashvini/models/nuclear_reservoir.py` reproduced the previous implementation (the wrapper over the staged code, itself checked against the original single-block loop) exactly, for every key of the result, for 15 combinations of switches and two seed masses, before the previous code was removed. What stays in the tests: `tests/test_hzbh_model.py` (the baryon budget closes in 13 configurations, invalid settings are refused), `tests/test_reservoir_stock_v2.py` (the legacy switches reproduce the frozen model), `tests/test_processes.py` (the process functions equal the frozen ones and the CGS functions the older Msun, Gyr ones) and the smoke reference of the driver.

## Not done yet

The one-zone model (`main.py`, `components/`) still has its own copies of inflow, star formation, winds and black hole growth. Moving it onto `processes/` needs a numerical comparison of the two where they overlap and is a separate step. The modules `paper_reservoir.py`, `hot_halo_correa18.py` and `black_holes_growth_slimdisk.py` are imported by `processes/` as they are; folding their contents into `processes/` is also separate.
