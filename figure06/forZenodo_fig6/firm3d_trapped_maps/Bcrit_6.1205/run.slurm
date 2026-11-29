#!/bin/bash
#SBATCH --job-name=tmap_6.1205
#SBATCH --nodes=1
#SBATCH --time=0:30:00
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --output=<ARCHIVE_ROOT>/firm3d_trapped_maps/Bcrit_6.1205/slurm_%j.out
# Trapped-particle Poincare map (firm3d examples/trapped_map_QI/trapped_map_QI.py, only the Bcrit line changed)
# for the beta=0 low-shear SQuID at B_crit = 6.12045118126693 T.
module load python cray-hdf5 cray-netcdf
conda activate firm3d_revisions
cd <ARCHIVE_ROOT>/firm3d_trapped_maps/Bcrit_6.1205
srun -n 128 -c 1 python -u trapped_map_QI.py
