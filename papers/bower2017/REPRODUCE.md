# Bower et al. (2017, MNRAS 465, 32), "The dark nemesis of galaxy formation"

```
python -m papers.bower2017.figures
```

Writes to `$ASHVINI_OUTPUT_DIR/bower2017`. The curves are the paper's analytic model (eqs 2-4, 9, 11 and Section 2.3); no Ashvini
model run is involved. The model's equations are in `ashvini/processes/buoyancy.py`; Ashvini also supplies the cosmology class,
virial quantities and the Moster et al. (2013) relation.

| Figure | Reproduced | Not reproduced |
|---|---|---|
| 2 | black hole against halo mass, and the inset | |
| 3 | corona crosses and outflow arrows | EAGLE density-temperature distribution |
| 4 | analytic line | observed black hole masses, EAGLE galaxies |
| 5 | dashed analytic lines | EAGLE densities |
| 1, 6, 7, A1 | | EAGLE results |

Not stated in the paper, and chosen here:

- **Binding-energy radius.** Only its scaling is given. Its normalisation, x0 = 0.94 of R200 at 1e12 Msun and z = 0, is fitted to
  one point, the end of the dashed line in Figure 2.
- **Feedback efficiency** 0.015 per rest mass accreted (the EAGLE value) and the Duffy et al. (2008) coefficients (from memory,
  not checked).
- **Seed times** of the coloured tracks in Figure 2.

Differences from the paper: a seed at 0.4 Gyr ends at log M_h = 13.46 here against 13.33 read off Figure 2, and one at 2 Gyr at
10.90 against 11.43 for the latest coloured track. The line in Figure 4 stops at lower mass than the paper's.

## The mechanism in model runs

`ashvini/components/buoyancy.py` holds two optional grid-integrator processes, off unless swapped into the chain.
`python -m studies.feedback.turnover` runs them on the trees, alone and with the model's AGN winds. The relation does not turn
over as it does in Moster et al. (2018). Median M* over theirs at 10^12.75 Msun, z = 0.1:

| black hole | ratio |
|---|---|
| none | 6.0 |
| the model's own, `msigma_energy` wind (lowers 10^11.75 to 0.18, too far) | 1.4 |
| buoyant, `msigma_energy` wind | 5.7 |
| buoyant, inflow cut off | 3.2 |
| buoyant, inflow cut off and `msigma_energy` wind | 3.0 |

`growth_model: hobbs_slimdisk` cannot be used on these trees: its black holes take nearly all the gas, leaving the median galaxy without stars.
