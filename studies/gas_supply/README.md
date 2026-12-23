# What changes the gas histories?

```
python -m studies.gas_supply.trials delay uv smoothing      # the papers' trees (data/inputs/merger_trees.h5)
```

- **Delay.** At 10^7 Msun a longer delay gives more final stars (3.5e3 Msun at 15 Myr, 9.2e3 at 200 Myr). Counting the delay as a number of
  time steps, as the papers did, gives 6.3e3.
- **Reionisation.** The model cuts the inflow but leaves the gas present. Evaporating it as well (a trial process, `Evaporate`) shortens the
  e-folding time of the gas from about 65 Myr to as little as 9 Myr.
- **Smoothing.** Delivering merger growth over 0.5 dynamical times (the default) lowers final stellar mass by 12-22% between 10^7 and
  10^11 Msun.
