#!/bin/bash
#SBATCH --job-name=gc_lossfrac
#SBATCH --nodes=1
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/lossfrac_%A_%a.out
# EP loss fraction at Bcrit = 6.24 T for the QI beta scan (Fig. 13b),
# using figure13/particle-tracing/fusion_distribution_classification.py from
# PAPER_ARCHIVE_LabbatePaulChambliss-2026. One beta per array task.
#
# [Added for the archive] beta = 0 is not in the array: its equilibrium file has no beta
# suffix. It was run separately on one node with the same script and settings:
#   cd $HERE/beta_0
#   srun -n 128 -c 1 python -u $HERE/fusion_distribution_classification.py EQUILIBRIUM.nc

BETAS=(0.002 0.004 0.006 0.008 0.01)
BETA=${BETAS[$SLURM_ARRAY_TASK_ID]}
HERE=<GAMMAC_REVIEWS_DIR>/particle_tracing

module load python cray-hdf5 cray-netcdf
conda activate firm3d_revisions

cd $HERE/beta_$BETA
echo "beta=$BETA  host=$(hostname)  start=$(date)"
srun -n 128 -c 1 python -u $HERE/fusion_distribution_classification.py \
    EQUILIBRIUM_$BETA.nc
echo "end=$(date)"
