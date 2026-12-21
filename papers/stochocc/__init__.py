"""
The Stochastic_Occupation paper (Power & Balu, low-mass halo discreteness).

The paper's numbers were made by the stochocc engine (github.com/doctorcbpower/Stochastic_Occupation). This directory makes them reproducible from Ashvini:

    REPRODUCE.md   each result set, figure and table -> command -> data, and which engine makes it
    registry.py    every result set of the manuscript: engine, command, whether Ashvini reproduces it, what is missing
    specs/         the comparison runs (JSON): presets or panel, histories, seeds, realisations
    run.py         the command line: list the tasks of a specification, or run one of them
    parity/        the two sides of the comparison (ashvini_*_side.py, stochocc_*_side.py), the history dumps, the cluster job scripts, verify_panel.py
    plots/         one script per figure (none yet)

No model physics lives here. The Ashvini side calls `ashvini.integrators.events.run_events`. The machinery that records a run is shared (`paper_drivers`).
"""
