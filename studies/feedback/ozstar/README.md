# The parameter sweep on OzSTAR / Ngarrgu Tindebeek

`../sweep.py` says what is sampled and how each set is scored. Edit its ranges before the first run.

1. Get the code onto a login node (clone the branch, or rsync the checkout), and run `setup.sh` as its header says.
2. Choose an output directory and set it on both machines' terms:
   `export ASHVINI_OUTPUT_DIR=/fred/<project>/$USER/ashvini`
3. From the machine that holds them, copy the four input files, keeping their paths (about 230 MB):

       cd ~/Currentwork/Ashvini
       rsync -avR feedback_testing/trees/lower_100.npz feedback_testing/trees/low_100.npz \
           feedback_testing/calib/haloes.npz feedback_testing/calib/metals.npz \
           <user>@nt.swin.edu.au:/fred/<project>/<user>/ashvini/

4. On the login node, with the venv active: `python -m studies.feedback.sweep design`
5. Submit set 0 (`sweep.sbatch` header), check its time and memory with `sacct -j <jobid> --format=JobID,Elapsed,MaxRSS`,
   then submit sets 1-64.
6. `python -m studies.feedback.sweep collect`, and copy `feedback_testing/sweep/` back.

Not tested on OzSTAR: the scripts follow the user guide at https://supercomputing.swin.edu.au/docs/. The time and memory
requests are generous against a laptop run: set 0 took 10.5 minutes on 9 processes, about 83 CPU-minutes, with at most
0.7 GB in one process. A venv has to be made again on each cluster.

# The DORCHA satellite sweep

`../dorcha_sweep.py` says what is sampled and scored. It needs one input file, made where the DORCHA data and the trees are:

    python -m studies.feedback.dorcha_sweep export
    cd ~/Currentwork/Ashvini
    rsync -avR feedback_testing/dorcha_sweep/inputs.npz <user>@nt.swin.edu.au:/fred/<project>/<user>/ashvini/

On the login node, with the venv active and `ASHVINI_OUTPUT_DIR` set as above:

    python -m studies.feedback.dorcha_sweep design

Submit block 0 (`dorcha.sbatch` header), check time and memory with `sacct`, then blocks 1-64. Copy
`feedback_testing/dorcha_sweep/` back and run `python -m studies.feedback.dorcha_sweep collect` where the Milky Way table is
(see `observed()` in `../dorcha.py`).
