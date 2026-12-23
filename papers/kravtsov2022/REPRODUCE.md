# Kravtsov & Manwadkar (2022, MNRAS 514, 2667), "grumpy", with Ashvini

```
python -m papers.kravtsov2022.run --foraois-config /path/to/foraois/config/planck2018_camb.yml
python -m papers.kravtsov2022.figures
```

Output goes to `~/Currentwork/Ashvini/kravtsov2022` (`--out`). Needs foraois for the merger trees.

The physics is written from the paper's equations. The authors' public code (github.com/virajvman/GRUMPY) was read to settle what the
paper leaves open; its default parameters differ from the paper's Table 1, and Table 1 is used here.

## Figures

| Figure | Script output | Status |
|---|---|---|
| 7, 8 | `fig07_...`, `fig08_...` | agree |
| 2, 3, 4, 6 | `fig02_...` to `fig06_...` | agree above M_h ~ 1e10 Msun; 5-10x fewer stars at 1e8 - 1e9 (see below) |
| 9 | `fig09_sizes` | agrees above M* ~ 1e7 Msun; larger than the paper's below (see below) |
| 10, 11, 12, 13 | `fig10_...` to `fig13_...` | similar by eye |
| 16, 17 | `fig16_...`, `fig17_...` | **differ** at low mass: half of haloes have M_V < 0 at 6-8x the paper's halo mass. M_V from its mass-to-light fit (eq. 38), not stellar population synthesis |
| 1 | none | not made |
| 5 | none | not possible: compares two resolutions of the ELVIS simulations |
| 14, 15 | none | need FSPS (not a dependency here) |

No observational data are plotted. The comparisons are by eye; no curve was digitised.

## Differences from the paper, and where they come from

The paper's haloes are ELVIS haloes and subhaloes; here they are isolated main-progenitor trees. A subhalo reaches its peak mass early and
then stops growing, so at a given M_h,peak it was more massive before reionisation and was smaller when it formed its stars. To test this,
the trees' growth was stopped at z = 2 or z = 4 (not part of run.py):

| Median | isolated (run.py) | growth stops at z = 2 | stops at z = 4 | paper |
|---|---|---|---|---|
| M* (Msun) at M_h,peak = 1e8 Msun | 2.4e2 | 7.3e2 | 4.6e3 | about 1e3 |
| half-mass radius (kpc) at M* = 1e4 Msun | 0.11 | 0.094 | 0.060 | 0.03 |
| at M* = 1e5 Msun | 0.24 | 0.24 | 0.12 | 0.08 |
| at M* = 1e6 Msun | 0.73 | 0.35 | 0.26 | 0.23 |

The same holds at M_h = 1e9 Msun (M* 4.9e3 isolated, 1.2e5 and 4.2e5 stopping at z = 2 and 4; paper 5e4) and for Figure 16 (half of haloes
have M_V < 0 at 1.1e8, 4e7 and 1.6e7 Msun; paper 1.7e7).

So satellite-like histories move both the faintest stellar masses (Figures 3 and 17) and the small-galaxy sizes (Figure 9) towards the
paper. This has not been checked with the ELVIS tracks themselves.

The paper's sizes above are medians of the coloured pixels of the printed Figure 9, so they are rough: points overlap and observations
cover some of them. At M* = 1e7, 1e9 and 1e10 Msun they are 1.2, 2.8 and 5.0 kpc, against 0.9, 3.4 and 5.3 kpc here.

Ruled out: the size recipe (the authors' code does the same as here), their floor on the dust abundance, the baryons they give each halo
at the start of its track (giving them here changes nothing), and unusually late growth of the trees (their medians follow McBride et al. 2009).

**Low end of Figure 16:** the trees stop at M_h = 3e7 Msun, so the rise of the no-reionisation curve is below the range.

## Check against the authors' code

On the same trees, this and the authors' code agree closely: see [grumpy_comparison](grumpy_comparison/README.md).

## Where this differs from the paper

- **Halo histories** are Zhang-Hui main-progenitor trees from foraois for isolated haloes, final masses log-uniform in 10^7.5 to
  10^11.7 Msun, not the ELVIS haloes and subhaloes around Milky Way hosts. Galaxy-by-galaxy agreement is not expected.
- **Yield:** 0.06 x (1 - R), as in the authors' code. With 0.06 as printed (eq. 35) metallicities are about 1.5 to 2 times higher than Figure 8.
- **Units:** the radiation field is normalised to 2.5e-3 Msun/yr/kpc^2 (the paper prints pc^-2), averaged over 2 pi R_d^2.
- **H2:** the erratum equations (20-24), not the alternative (25-28).
- **Initial conditions:** haloes start with no gas and no stars (the authors' code starts with 10 Msun of stars).
- **Time step:** 1500 steps uniform in log time; 3000 and 6000 change final stellar and gas masses by less than 0.01 dex (68 percent).
