#!/bin/bash
#SBATCH --job-name=fig11-repro
#SBATCH --account=YOUR_NERSC_PROJECT
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the reproduction directory}"
export PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mplconfig"
export XDG_CACHE_HOME="$PWD/.cache"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=8"
FIG11_PYTHON="${FIG11_PYTHON:-python3}"
srun --cpu-bind=cores "$FIG11_PYTHON" -u recompute.py "$@"
