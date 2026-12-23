# Papers: how a result is reconstructed

The repository holds **source only**. Results, figures and run records are written outside it, under `$ASHVINI_OUTPUT_DIR`
(default `~/Currentwork/Ashvini`, set in `ashvini/paths.py`). A paper is reproducible when a reader can do four things:

1. check out one tagged commit of this repository (the tag is named in the paper, e.g. `paper-critical-seeds-v1`);
2. install the pinned environment (`requirements-lock.txt`, or `pip install -e .[plots]`) and, for merger trees, the foraois commit named
   in the paper's `REPRODUCE.md`;
3. either regenerate the data with the commands in `REPRODUCE.md`, or download the archived data from Zenodo and check it against
   `data_manifest.json` (`python scripts/archive_outputs.py --verify <paper> <dir>`);
4. run the plotting commands in `REPRODUCE.md`, which read from the output root and write figures there.

## One directory per paper

```
papers/<paper>/
    REPRODUCE.md          figure/table -> command -> data table; the commit, foraois commit and environment used
    data_manifest.json    every archived file: path, size, SHA-256; the Zenodo DOI
    specs/                what each run does, as JSON: model or comparison, every keyword, trees, grids, seeds
    run.py                the command line: load a specification and run it (as a recorded run, or one task of it)
    plots/                one script per figure
    (anything else particular to the paper: tree handling, comparison scripts, ...)
paper_drivers/            the machinery every paper shares: run specification, provenance, manifest. No paper-specific code.
```

kravtsov2022 reproduces a published model of others (run.py, figures.py, REPRODUCE.md).

hzbh, stochocc, menon2024 and menon2025 follow this layout; a new paper copies it. published.py is how the last two were originally run. Models and physics are never in a paper's directory: they are in `ashvini/`.

`REPRODUCE.md` template:

| item in the paper | command | reads | writes |
|---|---|---|---|
| Fig. 1 | `python papers/hzbh/scripts/plot_mvm_fig1_boundary.py` | `mvm_production_results.json` | `paper_figures/mvm_fig1_boundary.pdf` |

Requirements:
- A paper's numbers come from a run made on a **clean, committed tree**. `paper_drivers/manifest.py` records the commits, source, and output hashes of a run, and refuses to run in production mode from a dirty tree.
- Everything stochastic is seeded and the seed is in the specification, not in the code.
- Large or slow results are archived (Zenodo) and listed with checksums, and is not committed. Small inputs a test needs live in `tests/`.
