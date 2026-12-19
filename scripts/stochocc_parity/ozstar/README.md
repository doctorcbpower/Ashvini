# Running the preset comparison on OzSTAR

128 independent tasks (8 presets x 16 histories), each about a few minutes on one core. Set up once, then submit.

On the laptop (the bundle holds the committed Ashvini code and the histories dump; see ../dump_histories.py):

    git archive --format=tar -o ashvini_parity.tar HEAD
    scp ashvini_parity.tar histories.npz scripts/stochocc_parity/ozstar/setup.sh cpower@<host>:/fred/oz009/cpower/

On the cluster login node:

    cd /fred/oz009/cpower && bash setup.sh ashvini_parity.tar histories.npz
    cd ashvini_parity && sbatch --array=0-127 Ashvini/scripts/stochocc_parity/ozstar/submit_presets.sbatch

Back on the laptop, when the jobs have finished:

    rsync -av cpower@<host>:/fred/oz009/cpower/ashvini_parity/results/ results_parity/
    python scripts/stochocc_parity/summarise.py results_parity main_Z014 scan_kroupa scan_chabrier scan_salp_nuK scan_wind0.5 scan_wind2.0 scan_rei8 scan_rei6

`setup.sh` makes its own venv from the Python of the existing Stochastic_Occupation venv and installs nothing into that venv.
