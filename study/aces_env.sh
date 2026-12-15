# The Python environment of the study on ACES. The other scripts source this
# file, so the two marked lines are the only place to edit.

module purge

# 1. A Python between 3.11 and 3.13, with its toolchain. List what ACES has
#    with `module spider Python`, then `module spider Python/<version>`
#    names the toolchain to load with it.
module load GCCcore/13.2.0 Python/3.11.5

# 2. Where aces_setup.sh puts the virtual environment. Keep it in scratch:
#    it holds about 25,000 files and 1 GB, and a home directory on ACES
#    allows 10,000 files and 10 GB.
export RLCONTROL_VENV="$SCRATCH/venvs/rlcontrol"

if [ -f "$RLCONTROL_VENV/bin/activate" ]; then
    source "$RLCONTROL_VENV/bin/activate"
fi

# one thread per run (see run_commands.sh)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
