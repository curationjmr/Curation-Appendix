#!/bin/bash
# -----------------------------------------------------------------------------
# One SLURM array task per recovery scenario (7 scenarios), each runs independently.
#
#   mkdir -p logs
#   jid=$(sbatch --parsable slurm_recovery_scenarios.sh)
#   sbatch --dependency=afterany:$jid --job-name=lsi_recovery_summary \
#          --time=01:00:00 --mem=16G --output=logs/summary_%j.out \
#          --wrap "julia run_recovery_scenarios.jl summarize"
#
# If a task hits the time limit, resubmit it (e.g. sbatch --array=3 ...): it resumes from
# its last checkpoint. Finished scenarios are skipped automatically.
# -----------------------------------------------------------------------------
#SBATCH --job-name=lsi_recovery
#SBATCH --array=1-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/recovery_%A_%a.out
##SBATCH --cluster=smp          # set cluster / partition as in your other LSI jobs
##SBATCH --partition=smp

module purge
module load julia               # use the same Julia module as your other LSI runs

cd "$SLURM_SUBMIT_DIR"
# add --project=<path to Codes/LSI> if you run the LSI code inside that environment
julia -t "$SLURM_CPUS_PER_TASK" run_recovery_scenarios.jl "$SLURM_ARRAY_TASK_ID"
