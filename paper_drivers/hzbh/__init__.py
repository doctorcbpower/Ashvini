"""
Driver for the high-redshift black hole growth paper (hzbh).

Layering. ``ashvini`` holds the physics. This package holds only the machinery that makes a number traceable:

    runspec.py     what was asked for: a run specification whose every model keyword is written out, defaults included
    provenance.py  what produced it: git state of the code, hashes of the modules that were imported, the environment
    manifest.py    the record: a Run context manager that refuses a dirty tree in production mode, writes manifest.json
                   next to the outputs, and can later verify that the output files are the ones the manifest describes

Nothing here changes a model result. See docs/HZBH_DRIVER.md for the intended workflow.
"""
