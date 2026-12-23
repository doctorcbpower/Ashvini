# Ashvini against GRUMPY

```
python -m papers.kravtsov2022.run --foraois-config /path/to/foraois/config/planck2018_camb.yml      # trees and Ashvini's results
export GRUMPY_DIR=/path/to/GRUMPY
python -m papers.kravtsov2022.grumpy_comparison.run_grumpy        # GRUMPY on the same trees
python -m papers.kravtsov2022.grumpy_comparison.compare           # medians, z = 0 stellar-to-halo mass relation, figures
python -m papers.kravtsov2022.grumpy_comparison.sizes             # half-mass radii
python -m papers.kravtsov2022.grumpy_comparison.same_histories    # the part due to the halo histories
python -m papers.kravtsov2022.grumpy_comparison.satellite_histories   # against the published figures
```

GRUMPY's results and the figures go to `~/Currentwork/Ashvini/kravtsov2022/grumpy`.

## Results

GRUMPY (github.com/virajvman/GRUMPY, commit a8936dd; no licence, nothing from it is in this repository) was run on the same 800 trees with
Table 1 parameters. Median stellar masses agree to about 10 per cent, and halo by halo:

| Ashvini / GRUMPY in M*, for M_h (Msun) | < 1e9 | 1e9 - 1e10 | 1e10 - 1e11 | > 1e11 |
|---|---|---|---|---|
| each code's own halo history | 0.95 | 0.78 | 0.95 | 1.08 |
| Ashvini given GRUMPY's M_h(t) | 0.95 | 0.98 | 1.00 | 1.09 |

Most of the difference between 1e9 and 1e10 Msun is GRUMPY's track fitting (its haloes end about 20 per cent above the tree's mass).
So the gap to the published figures comes mainly from the haloes, not from the model.

Two notes on these scripts' output:
- `sizes` shows the codes close at M* = 1e5 and 1e8 Msun but 25 to 60 per cent apart in some other bins (1e4, 1e6, 1e9), where the
  GRUMPY sample is 11 to 27 haloes.
- `satellite_histories` puts the isolated haloes' M_V = 0 half-lit mass at 1.3e8 Msun, with its own binning; REPRODUCE.md quotes 1.1e8.
