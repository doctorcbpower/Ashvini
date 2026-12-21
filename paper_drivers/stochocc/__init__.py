"""
Driver for the Stochastic_Occupation paper (Power & Balu, low-mass halo discreteness).

The paper's numbers were made by the stochocc engine (github.com/doctorcbpower/Stochastic_Occupation). This package holds what makes them
reproducible from Ashvini:

    registry.py      every result set of the manuscript: which engine made it, how a reader regenerates it, whether Ashvini reproduces it
    verify_panel.py  the parity gates: Ashvini's event integrator against the stochocc engine on the 48-tree panel, pass or fail

No model physics lives here. The Ashvini side of a run is `scripts/stochocc_parity/ashvini_panel_side.py` (and `ashvini_side.py` for the
production presets), which call `ashvini.integrators.events.run_events`.
"""
