# Ashvini's event integrator against Stochastic_Occupation

Question: does `run_events` (Ashvini) give what the engine of Stochastic_Occupation (stochocc) gives, on the halo histories and settings
of the discreteness paper? Compared: the final stellar mass of the smooth control, and the offset
Delta = <M_star, stochastic> / M_star, smooth - 1, for the 16 histories of the atomic-gate production set (preset `main`).

How: `papers/stochocc/parity/dump_histories.py` (run in stochocc's environment) writes each history from its threshold crossing to z = 5.
`papers/stochocc/parity/compare_cells.py` runs Ashvini on it with the settings that mean the same: Salpeter 8-100 Msun, Georgy+13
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

## Other presets (eps_fb = 0.5, 16 histories, 100 realisations per cell and code, own seeds for every cell, OzSTAR: `papers/stochocc/parity/ozstar/`)

Mean over the histories of Delta(Ashvini) - Delta(stochocc), in percentage points, with its standard error, with and without history 4018 (the gate
knife edge described above, an outlier in every row).

| preset | smooth control A/S | median Delta stochocc | median Delta Ashvini | mean difference, all 16 | without 4018 |
|---|---|---|---|---|---|
| `main_Z014` (lifetimes at Z = 0.014) | 0.9967-1.0007 | 6.96% | 7.00% | +0.07 +- 0.23 | +0.17 +- 0.24 |
| `scan_kroupa` | 0.9944-1.0008 | 7.30% | 7.95% | +0.15 +- 0.21 | +0.22 +- 0.22 |
| `scan_chabrier` | 0.9943-1.0008 | 7.07% | 7.99% | +0.05 +- 0.21 | +0.14 +- 0.22 |
| `scan_salp_nuK` (coupling x 1.5) | 0.9997-1.0007 | 9.94% | 10.36% | +0.01 +- 0.26 | +0.10 +- 0.28 |
| `scan_wind0.5` (wind travel time) | 0.9998-1.0015 except 4018 (1.04) | 0.04% | 0.06% | -0.40 +- 0.08 | +0.04 +- 0.07 |
| `scan_wind2.0` | 0.9982-1.0005 except 4018 (1.02) | 0.05% | 0.02% | -0.12 +- 0.03 | -0.01 +- 0.02 |
| `scan_rei8` (reionisation at z = 8, gas suppressed) | 0.9995-1.0044 | 30.05% | 30.63% | -1.1 +- 1.1 | -0.9 +- 1.2 |
| `scan_rei6` | 1.0000-1.0007 | 9.83% | 10.21% | +0.24 +- 0.59 | +0.41 +- 0.63 |

Every preset agrees within the sampling error once 4018 is set aside. (In the wind rows the delay removes the offset in both codes, so the spread is tiny and
a z-score is meaningless: the differences are 0.04 and -0.01 points.) The two cells that differ are 4018's: its Delta is 1-2 points low in most rows, 7 points
low at wind 0.5 and 4.4 points low at `scan_rei8`.

A first pass on this run was invalid: a bug in `ashvini_side.py` left every Ashvini cell on the same 100 seeds, and it showed as a 5-point gap in `scan_rei8`.
It was fixed (commit c441873) and the Ashvini side rerun; the numbers above are from the rerun.

Supply of gas under reionisation: Ashvini evaluates the suppression at the start of each substep, as stochocc's default rule does, and the stored
paper results (P1) reproduce bit for bit with that rule (`STOCHOCC_ACC` unset). Both codes also have a partition-independent alternative that reads the supply
from one cumulative table with the suppression at each interval's midpoint (Ashvini: `integrated_supply=True`, stochocc: `STOCHOCC_ACC=1`). Ashvini's
table follows stochocc's to 1% in cumulative supply, but the two do not give the same smooth controls (0.95-0.99): stochocc's 40000-interval table
starts before the threshold crossing and smears the merger step at the crossing across a coarse interval, so for history 4015 it supplies 17171 Msun
where its own table integrates to 9711. The paper does not use this rule, so it is left off in Ashvini by default.

Further presets, now implemented in Ashvini: `main_texp` (`sn.lifetime_scale = 1.15`), `clipoff` (`events.clip_reservoir = False`: an explosion removes its full demand
and the gas may go negative), `linear` (also `events.linear_signed = True`: no gas threshold, negative gas forms negative stars whose explosions carry weight -1)
and `scan_kscale{2,4,8}` (`sn.event_size_factor = 1/k` together with `sn.E_SN_erg = 1e51/k`; the factor alone changes only the number of events). All are off by default.
Local smooth controls on histories 4001, 4005, 4009 at eps 0.5: `main_texp` 1.0000-1.0004, `clipoff` 1.0004, `scan_kscale4` 1.0001-1.0004. `linear` agrees to 0.01-0.03% at eps 0.01 and 0.1
on history 4009 but is 5% high at eps 0.5 (3.20e6 against 3.04e6 Msun); both codes are converged in the step there and Ashvini's result moves by 0.04% for a 0.04% change in the
initial gas, so it is not a sensitivity to small differences. The cause is not found. The H2 gate, metals, momentum closure, top-heavy IMF and the coupling variants are in the panel comparison below.

The cluster comparison of these presets (100 realisations, `ozstar/submit_presets_p1.sbatch`, run 21 December 2026) is below.

Difference in Delta, Ashvini minus stochocc, mean over the histories in percentage points. The 16 histories are at eps 0.5.

| preset | smooth control A/S | median Delta stochocc | median Delta Ashvini | mean difference, all 16 | without 4018 |
|---|---|---|---|---|---|
| `main_texp` | 0.9891-1.0009 | 5.76% | 6.39% | 0.04 +- 0.23 | 0.19 +- 0.24 |
| `clipoff` | 0.9992-1.0007 | 0.45% | 0.36% | -0.09 +- 0.24 | 0.14 +- 0.26 |
| `scan_kscale2` | 0.9998-1.0006 | 3.59% | 4.20% | -0.15 +- 0.17 | -0.05 +- 0.17 |
| `scan_kscale4` | 0.9998-1.0006 | 1.68% | 2.10% | 0.08 +- 0.12 | 0.17 +- 0.12 |
| `scan_kscale8` | 0.9998-1.0006 | 0.82% | 1.05% | 0.01 +- 0.09 | 0.04 +- 0.09 |

Without 4018 no history differs by more than 2.5 standard errors. With it, the largest differences are 4018's (the gate knife edge above):
-3.6 points in `clipoff`, -2.3 in `main_texp`.

`linear` (stochocc's 6 histories; 4009 is missing because its stochocc side did not finish): at eps 0.1 the smooth controls agree to 0.02% and Delta to
1 point. At eps 0.5 the controls range from 0.956 to 1.037 and the standard errors are 4-12 points, so the agreement within errors tests little. The 5% gap
on 4009 is still open.

Two cells (`clipoff` and `main_texp` on 4018), rerun locally with the current code, reproduce the cluster's Ashvini values to better than 1 part in 10^8.

## Panel comparison (48 trees, 27 configurations, 8 realisations per cell and code; `papers/stochocc/parity/ozstar/submit_panel.sbatch`)

Trees are anchored at z_obs = 15, 10, 5 with masses 5e5 x 1.4663^k (tree seeds 10000+i, M_res = 1e4), and each is run through the H2 (M_h >= 7e5) and,
where it applies, the HI (T_vir >= 1e4 K) gate, with reionisation at z = 8 and the 27 configurations in `panel_configs.py`. Both codes read the tree's own
nodes (`dump_panel_histories.py --native`), the merger nodes included.

Smooth controls. The median ratio of Ashvini to stochocc stellar mass is 1.0004-1.0010 in every configuration, and the stellar metallicity agrees to 1.0000-1.0015.
Ranges are within +-0.7% for the base, weak, return, metal and momentum variants. Three cells lie outside 1.5%, all on the tree
`5.0_2.297e+07_10000` (`H2_strong` 0.968, `H2_e03` and `H2_cut3e7_e03` 0.982); they are not understood. The heavy tree `5.0_1.062e+08_10000` agrees to 0.03-0.06%.

Stochastic realisations. The per-configuration mean of (Ashvini minus stochocc) in the offset <M*>/M*,smooth - 1, over trees, is within 3 sigma of zero for every
configuration. The largest are `H2_tophv` -4.7 +- 2.1 pp, `H2_strong` -3.0 +- 1.2, `H2_cut1e7_e01` -2.2 +- 0.8, `H2_cut3e7_e03` -2.2 +- 0.9 and `H2_base` -0.9 +- 0.5. Twenty
of the 27 means are negative, by about 1 pp on average. That is not significant, but it is the one systematic hint left; more realisations on a few trees would settle it.
With only 8 realisations the per-tree offsets are heavy-tailed, and an apparent +11 pp in `H2_return` that appeared in an earlier run was noise (+0.1 +- 1.3 pp at 100 realisations).

Findings on the way:

- A merger is two nodes at the same redshift in a stochocc tree. `HaloHistory` sorted with an unstable `argsort`, which scrambled those ties and gave the heavy tree 31985
  against 20337 Msun. The sort is now stable and a test covers it (`tests/test_halo_history.py`). The mass profile then matches the tree to 1e-14.
- Resampling a tree onto 2001 uniform times turns each merger into a ~1.3 Myr ramp and lets the start-of-substep supply rule integrate up it (+18% on the heavy tree).
  The panel therefore uses the tree's nodes. Neither code's physics was at fault.
- The 1 Myr production step is not converged at strong coupling (eps = 0.5): on `15.0_1.075e+06_10000` Ashvini gives 420.5, 408.9 and 408.1 Msun at 1, 0.25 and 0.0625 Myr, stochocc 415.7,
  409.4 and 410.3. The codes agree to about 0.5% when converged, and each is 1-3% high at 1 Myr. The paper's strong-coupling numbers use the 1 Myr step.
- Speed. A black-hole step converted a growing list to an array every substep, making a run quadratic, and redshift lookups were repeated 13 times per substep. After the
  fixes (bit-identical results) the heavy tree takes 17 s against 10 s for stochocc, and Ashvini is within 1.5-2x on other trees.

## Not covered

The cosmology
is not matched (Ashvini's events use Planck18), only the threshold is. Ashvini's grid integrator is not part of this comparison.
