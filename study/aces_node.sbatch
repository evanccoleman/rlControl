#!/bin/bash
# One whole ACES node working through a stage, 96 runs at a time.
# Submit from the repo root:
#
#   sbatch study/aces_node.sbatch study/commands/gateA.txt
#   sbatch --time=04:00:00 study/aces_node.sbatch study/commands/gateB.txt
#
# A stage with more than 96 runs keeps the node until all are done; to use
# several nodes, split the commands file and submit one job per piece.
# Submitting the same file again only reruns what did not finish.

#SBATCH --export=NONE                 # start from a clean login environment,
#SBATCH --get-user-env=L              # as HPRC's example job files do
#SBATCH --job-name=rlmem
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=480G
#SBATCH --output=outputs/logs/node.%j.out
##SBATCH --account=ACCOUNTNUMBER      # only if `myproject` lists more than one

source study/aces_env.sh
bash study/run_commands.sh "${1:?give the commands file of a stage}" "$SLURM_CPUS_PER_TASK"
python study/collect_results.py
