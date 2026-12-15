#!/bin/bash
# The same stage as a job array: one run per array task, one core each.
# ACES runs at most 40 of a user's jobs at once, so give the array that
# limit. Submit from the repo root, with the number of lines of the file:
#
#   sbatch --array=1-36%40 study/aces_array.sbatch study/commands/gateA.txt
#
# 5 GB is what one core is charged for on ACES; asking for more memory
# costs more service units.

#SBATCH --export=NONE                 # start from a clean login environment,
#SBATCH --get-user-env=L              # as HPRC's example job files do
#SBATCH --job-name=rlmem
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --output=outputs/logs/array.%A_%a.out
##SBATCH --account=ACCOUNTNUMBER      # only if `myproject` lists more than one

source study/aces_env.sh
command=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${1:?give the commands file of a stage}")
echo "$command"
bash -c "$command"
