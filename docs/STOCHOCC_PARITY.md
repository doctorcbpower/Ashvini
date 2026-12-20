# Ashvini's event integrator against Stochastic_Occupation

Question: does `run_events` (Ashvini) give what the engine of Stochastic_Occupation (stochocc) gives, on the halo histories and settings
of the discreteness paper? Compared: the final stellar mass of the smooth control, and the offset
Delta = <M_star, stochastic> / M_star, smooth - 1, for the 16 histories of the atomic-gate production set (preset `main`).

How: `scripts/stochocc_parity/dump_histories.py` (run in stochocc's environment) writes each history from its threshold crossing to z = 5.
`scripts/stochocc_parity/compare_cells.py` runs Ashvini on it with the settings that mean the same: Salpeter 8-100 Msun, Georgy+13
lifetimes at Z = 0.002, energy closure with eps_fb, a 1e4 K threshold for star formation, f_b = 0.157, initial gas f_b M_h at the crossing, and
eps_ff = 0.05 expressed in Ashvini's free-fall time (0.05 x 0.141 / 0.2047). The stochocc results are the stored `results/P1_main_s*.json`,
which a rerun through `driver/` reproduces bit for bit (96 of 96 cells).

## Result

1. **Toy minihalo, both closures** (`tests/test_stochocc_agreement.py`, needs the lifetime tables via `DATA_DIR`): 200 realisations per code
   agree on stars formed and gas removed within four standard errors, and on the scatter within 35 per cent. 7 passed.
2. **Real histories, smooth control**: Ashvini / stochocc final stellar mass = 0.9998 to 1.0006 on all 16 histories at eps_fb = 0.5, with the
   threshold matched (below). At 0.1, 0.3, 0.5 and 1.0 over 64 cells: within 0.1 per cent except one cell (0.7 per cent).
3. **Per-explosion statistics** (4000 and 4002 at eps_fb 0.5, 4000 at 0.1): gas-limited fraction 0.692 / 0.690, 0.670 / 0.667, 0.196 / 0.194
   (stochocc / Ashvini); energy-use efficiency 0.348 / 0.353, 0.358 / 0.366, 0.819 / 0.822; same number of explosions per star formed.
4. **Delta, independent seeds** (eps_fb = 0.5, 200 realisations each, fresh seeds in both codes): median over the 16 histories 7.51 per cent
   (stochocc) and 7.71 per cent (Ashvini); mean difference -0.29 +- 0.17 points. Per history the differences are within about one standard
   error, with one exception (below).

## What was found on the way

* **The threshold is a knife edge for histories selected at the crossing.** The paper starts each history where T_vir first reaches 1e4 K.
  After that T_vir can fall by only a few kelvin, so star formation stops again within a few Myr, and when it stops depends on T_vir at the
  0.06 per cent level. The two codes' T_vir differ by that much (cosmology: Planck18 against Omega_m = 0.312; physical constants). Without
  matching, history 4018's smooth control differs by +23 per cent (eps_fb 0.3) and -6.5 per cent (0.1). Scaling the threshold by the ratio of
  the two T_vir at the crossing (`--match`) brings both to 1 per cent. The same sensitivity is in the paper's own setup.
* **History 4018 still differs in Delta** after matching (-2.3 points, about four standard errors): the gate opens and closes repeatedly
  along that history and a single ratio does not match it everywhere. Not resolved.
* **The stored Delta values depend on the 50 baryon seeds.** Every cell of the production set uses the same seeds (8000-8049), so the
  16 histories share one noise realisation. With 300 fresh seeds stochocc gives 7.06, 2.06, 3.34, 8.65 per cent for 4000-4003 at eps_fb = 0.5,
  against 8.10, 2.58, 5.04, 10.24 per cent stored. Against the stored values Ashvini's median Delta is 1.5 to 2.5 points low at every coupling;
  against fresh seeds that offset disappears. Errors on the paper's Delta should not treat the histories as independent.
* **Node spacing does not matter** (0.05-2.7 Myr tested): the event integrator interpolates the history and takes its own substeps.

## Other presets (eps_fb = 0.5, 16 histories, 100 fresh seeds per cell and code, run on OzSTAR with `scripts/stochocc_parity/ozstar/`)

| preset | smooth control A/S | median Delta stochocc | median Delta Ashvini | verdict |
|---|---|---|---|---|
| `main_Z014` (lifetimes at Z = 0.014) | 0.9967-1.0007 | 6.96% | 7.00% | agree |
| `scan_kroupa` | 0.9944-1.0008 | 7.30% | 7.26% | agree |
| `scan_chabrier` | 0.9943-1.0008 | 7.07% | 7.15% | agree |
| `scan_salp_nuK` (coupling x 1.5) | 0.9997-1.0007 | 9.94% | 9.98% | agree |
| `scan_wind0.5`, `scan_wind2.0` (wind travel time) | 0.998-1.0015 except 4018 | 0.04%, 0.05% | 0.00%, 0.02% | agree (the delay removes the offset in both) |
| `scan_rei8` (reionisation at z = 8, gas suppressed) | 0.9995-1.0044 | 30.05% | 22.93% | **differ**, -5.4 +- 1.1 points |
| `scan_rei6` | 1.0000-1.0007 | 9.83% | 8.64% | differ, -1.9 +- 0.6 points |

For the first six rows the mean difference in Delta is -0.2 to -0.5 points (standard error 0.2); history 4018 is the largest outlier in every row
(its gate is the knife edge described above). In the wind rows 4018 has a control ratio of 1.04 and 1.02.

**Reionisation.** The differences are largest in the histories with the fewest stars (hundreds of solar masses; Delta 35-50%).
Stochocc's original rule evaluates the suppression of the supply at the start of each substep; its corrected rule (`STOCHOCC_ACC=1`, audit
2026-11-04) integrates it over the interval, and the paper's final results use the corrected rule. Ashvini's event integrator uses the start-of-substep
rule (`integrators/events.py`, EventSupply), so its smooth controls agree with stochocc's *original* rule to 1e-3 and with the corrected rule only
to 0.90-0.998. Rerunning stochocc with the corrected rule leaves its Delta at 29.3% (rei8) and 9.6% (rei6), so the 6-7 point gap in Delta is
not explained by the supply rule. Not resolved. Two things follow: Ashvini needs the corrected supply rule before it can reproduce the paper's
reionisation results, and the Delta of the reionised cases should not be taken from either code until the gap is understood.

Not run: `main_texp`, `clipoff`, `linear` and `kscale` (no Ashvini equivalent), the H2 mass gate, metals, momentum closure, top-heavy IMF and the
coupling variants of the panel runs.

## Not covered

Other presets (reionisation, the H2 gate, metals, momentum closure, top-heavy IMF, coupling variants) were not compared. The cosmology
is not matched (Ashvini's events use Planck18), only the threshold is. Ashvini's grid integrator is not part of this comparison.
