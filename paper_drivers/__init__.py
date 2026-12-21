"""
The machinery shared by every paper; it contains no model physics and nothing particular to one paper.

    runspec.py     what was asked for: a run specification whose every model keyword is written out, defaults included
    provenance.py  what produced it: git state of the code, hashes of the modules that were imported, the environment
    manifest.py    the record: a Run context manager that refuses a dirty tree in production mode, writes manifest.json
                   next to the outputs, and can later verify that the output files are the ones the manifest describes

Each paper has its own directory under ``papers/<paper>/`` with the same layout: REPRODUCE.md, data_manifest.json, specs/, run.py, plots/.
The machinery changes no model result. See docs/HZBH_DRIVER.md for the intended workflow.
"""
