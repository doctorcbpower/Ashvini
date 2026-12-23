# What do black hole growth and winds do?

```
python -m studies.black_holes.trials z5      # the papers' trees (data/inputs/merger_trees.h5)
python -m studies.black_holes.trials z0      # new trees to z = 0 (foraois, or the cached feedback_testing trees)
```

All runs use the standard Eddington limit (`bh.eddington_multiplier: 9`). The default (1.0) has no radiative efficiency in it.

- The default wind removes 0.5 times the mass the hole gains and barely changes a galaxy.
- An energy-driven wind from the seed onwards overshoots: at 10^11 Msun, z = 5, stars fall from 2.7e8 to 1.8e7 Msun.
- Switching it on above the M-sigma mass (`bh.wind_model: "msigma_energy"`, coupling 5e-4) gives 1.9e8 Msun, close to Moster et al. (2018)
  at z = 5.
- To z = 0 the switched wind removes far too many stars below 10^14 Msun, and no case gives a peak in M*/M_h.
