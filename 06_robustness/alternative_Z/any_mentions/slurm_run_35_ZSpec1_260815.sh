#!/bin/bash
#SBATCH --job-name=julia_all
#SBATCH --partition=htc
#SBATCH --constraint=turin        
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=120:00:00
#SBATCH --output=julia_turin_CloseOriginals_%j.out

set -x   # <<< show every command as it runs

# Enable asdf
. $HOME/.asdf/asdf.sh

# Activate Julia 1.12.1 from ASDF
asdf global julia 1.12.1



echo ">>> which julia?"
which julia

echo ">>> Julia version:"
julia --version

# Go to the directory from which sbatch was called
cd "$SLURM_SUBMIT_DIR"
echo ">>> SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"
echo ">>> PWD in bash: $(pwd)"

# Give Julia all allocated CPUs
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo ">>> JULIA_NUM_THREADS=$JULIA_NUM_THREADS"

echo ">>> Test tiny Julia command"
julia --project=. -e 'using Dates; println("tiny test inside Julia at ", Dates.now()); flush(stdout)'

echo ">>> Now running main script"
julia --project=. \
  Robustness/Zspec_zero_one/76_V35_julia_20260815_AllData.jl

echo ">>> Bash script finished."
