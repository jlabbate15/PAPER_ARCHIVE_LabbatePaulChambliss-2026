#!/bin/bash
#SBATCH --job-name=delta_res
#SBATCH --nodes=1
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --time=00:30:00
#SBATCH --output=<GAMMAC_REVIEWS_DIR>/proxy_tools/logs/delta_res_%j.out
# compute_delta_res_Bcrit.py for one equilibrium and weighting on a compute node.
# Usage: sbatch run_delta_res.slurm <eq.h5> <out_prefix> <weight> Bcrit1 Bcrit2 ...
# (proxy_tools.delta_res.slurm_command() prints this line for a notebook case.)
module load python
conda activate firm3d_revisions
export JAX_PLATFORMS=cpu
unset PYTHONPATH
EQ=$1; PREFIX=$2; WEIGHT=$3; shift 3
echo "eq=$EQ prefix=$PREFIX weight=$WEIGHT host=$(hostname) start=$(date)"
python -u <GAMMAC_REVIEWS_DIR>/proxy_tools/compute_delta_res_Bcrit.py \
    "$EQ" "$PREFIX" --weight "$WEIGHT" "$@" 2>&1 | grep -v custom_call
echo "exit=${PIPESTATUS[0]} end=$(date)"
