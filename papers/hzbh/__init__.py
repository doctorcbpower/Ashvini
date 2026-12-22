"""
The high-redshift black hole growth paper (hzbh).

The model is Ashvini's (``ashvini.models.nuclear_reservoir``); this directory holds what is particular to the paper:

    REPRODUCE.md   each figure and table of the paper -> command -> data
    specs/         the run specifications (JSON): model, every keyword, tree source, grid, seeds
    run.py         the command line: load trees, find the critical seeds, record the run
    trees.py       halo histories: built once, stored with a hash, reused
    plots/         the plot of the recorded runs
    scripts/       the generators, figure scripts and diagnostics that predate the run record (see REPRODUCE.md)

The machinery that records a run (specification, provenance, manifest) is shared by all papers and lives in ``paper_drivers``.
"""
