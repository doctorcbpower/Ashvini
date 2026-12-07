"""
Driver for the high-redshift black hole growth paper (hzbh).

Layering. ``ashvini`` holds the physics (``ashvini.processes``). This package holds the model of the paper and the machinery
that makes a number traceable.

The model of the paper:

    model.py          the parameters and the step loop, written out in one file, calling ashvini.processes
    critical_seed.py  the critical seed mass found by bisection on that model, and the single-crossing check
    run.py            the command line: load trees, set up the grid, find the critical seeds, record the run

The machinery:

    runspec.py     what was asked for: a run specification whose every model keyword is written out, defaults included
    provenance.py  what produced it: git state of the code, hashes of the modules that were imported, the environment
    manifest.py    the record: a Run context manager that refuses a dirty tree in production mode, writes manifest.json
                   next to the outputs, and can later verify that the output files are the ones the manifest describes

The machinery changes no model result. See docs/HZBH_DRIVER.md for the intended workflow.
"""
