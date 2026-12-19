#!/bin/bash
#SBATCH --job-name=julia_all
#SBATCH --partition=htc
#SBATCH --constraint=turin        
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=240:00:00
#SBATCH --output=julia_turin_all_%j.out

set -x   # <<< show every command as it runs

# Enable asdf
. $HOME/.asdf/asdf.sh

# Activate Julia 1.12.1 from ASDF
asdf global julia 1.12.1

echo ">>> which julia?"
which julia

echo ">>> Julia version:"
julia --version

# Go to the project directory (so pwd() is what you expect)
cd /ihome/mameri/mia65/ix1_mameri/Curation
echo ">>> PWD in bash: $(pwd)"

# Give Julia all allocated CPUs
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo ">>> JULIA_NUM_THREADS=$JULIA_NUM_THREADS"

echo ">>> Test tiny Julia command"
julia --project=. -e 'using Dates; println("tiny test inside Julia at ", Dates.now()); flush(stdout)'

echo ">>> Now running main script"
julia --project=. \
  76_V35_julia_20260909_AllData_15burn_RE.jl

echo ">>> Bash script finished."
