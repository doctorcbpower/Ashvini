# Which feedback reproduces the stellar-to-halo mass relation?

Trials against Moster, Naab & White (2018). None of these prescriptions is part of the default model: they are processes put into
the grid integrator's chain (`ashvini/components/disc_winds.py`, `preventive.py`, `gas_cycle.py`; physics in `processes/feedback.py`
and `processes/cooling.py`).

```
python -m papers.kravtsov2022.run --foraois-config /path/to/planck2018_camb.yml      # first: the smaller set of trees
python -m studies.feedback.trials all                                                 # or one of the studies below
python -m studies.feedback.plot mach "fiducial + mach 0.1 slope 4"
python -m studies.feedback.ladder all
```

Outputs go to `$ASHVINI_OUTPUT_DIR/feedback_testing` (default `~/Currentwork/Ashvini`). Trees made with foraois' numba sampler are not
guaranteed to come out the same from the same seed, so the cached trees in `feedback_testing/trees` are the ones behind the numbers.

## trials.py: on the Kravtsov & Manwadkar set-up

Slope is d log M* / d log M_h at z = 0.1 over 10^10.5 - 10^11.5 Msun; Moster's is 2.67. The fiducial model gives 1.70 on these trees.

| Study | What it varies | Result |
|---|---|---|
| `scaling` | wind exponent, normalisation and offset | exponent 0.6-0.7 gives 2.4-2.5, matching at z = 0.1 only; 2-5 times low at z >= 1 and needs more than the supernova energy below 10^10.3 Msun |
| `surface_density` | loading set by disc surface density and metallicity | best only where the energy limit sets it everywhere |
| `cutoff` | the inflow cut-off above 4e11 Msun | accounts for part of the shortfall of massive haloes, mostly at z = 0.1 |
| `switching` | momentum driving rolling over to energy driving | 1.3 - 1.6: the two differ by one power of v_esc only |
| `prevention` | a hot wind holding back the infall, fixed coupling | lowers stellar mass, hardly steepens: regulated star formation cancels the halo mass dependence |
| `mach` | coupling rising as v_c^-2 or v_c^-4 | up to 2.07; closest match of all, but the law is chosen, not derived |
| `cooling` | coupling from the cooling of the shocked gas | 1.5 - 1.6: cooling is fastest in small haloes, the wrong trend |

## ladder.py: a simple model, one process at a time

On trees to 10^14 Msun, at z = 0 and 2. A disc star formation law and the return of ejected gas give a peak in M*/M_h and a hot-halo
cut-off trims above it; the slope below the peak stays too shallow. Two gas zones did better than one in slope and peak; the crude
three-zone version (an outer disc with a free timescale) did not improve on two.

## Limits

Isolated main-progenitor haloes only, no mergers. Values were chosen on coarse grids by eye, not fitted. Moster's relation is constrained
above about 10^10.5 Msun at low redshift.
