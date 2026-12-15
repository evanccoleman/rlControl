#!/bin/bash
# Runs the commands of one stage, several at a time: on your own machine,
# or inside a cluster job (aces_node.sbatch calls it).
#
#   bash study/run_commands.sh study/commands/smoke.txt 4
#
# The second argument is how many runs go at once (default: the cores of
# the cluster job, or 2). Runs that have already finished are skipped, so
# running the same file again only does what is left.

set -u
COMMANDS=$(realpath "${1:?usage: bash study/run_commands.sh COMMANDS_FILE [RUNS_AT_ONCE]}")
AT_ONCE=${2:-${SLURM_CPUS_PER_TASK:-2}}

cd "$(dirname "$0")/.."      # the commands are written for the repo root
mkdir -p outputs/logs

# one thread per run: the networks are small, and the runs share the cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "$(date)  $(grep -c . "$COMMANDS") commands from $COMMANDS, $AT_ONCE at a time"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    bash -c "$line" &
    while [ "$(jobs -rp | wc -l)" -ge "$AT_ONCE" ]; do
        wait -n
    done
done < "$COMMANDS"
wait
echo "$(date)  done"
