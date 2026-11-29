#!/bin/bash
#SBATCH --job-name=Dres_Bscan
#SBATCH --nodes=8
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --time=0:30:00
#SBATCH --output=<GAMMAC_REVIEWS_DIR>/Dres_optimized/particle_tracing/logs/Bscan_%j.out
# EP loss fraction vs B_crit for the Dres_optimized QA equilibrium (FIRM3D), as in Fig. 6(a):
# 40 B_crit evenly spaced from the global min|B| to the global max|B| (4.347266 .. 6.215300 T,
# from Dres_optimized/data/Gamma_c_Bcrit.npz), 1000 particles per B_crit initialized in the fusion
# birth distribution, t_max = 0.1 s, resolution 48 (defaults of fusion_distribution_classification_fig6a.py,
# unmodified), firm3d = firm3d_revisions/firm3d.
# Usage: sbatch run_Bscan.slurm <chunk 0..4>   -> B_crit indices 8*chunk .. 8*chunk+7, one per node.
# Each Bcrit_<x>/wout_scan60_loss_fraction_vs_Bcrit.txt holds one row: Bcrit, loss_count, loss_fraction
# (NaN if particle initialization failed, i.e. no birth position with |B| < B_crit was found).
HERE=<GAMMAC_REVIEWS_DIR>/Dres_optimized/particle_tracing
SCRIPT=<GAMMAC_REVIEWS_DIR>/particle_tracing/fusion_distribution_classification_fig6a.py
# VMEC equilibrium (kept outside the package, with the other equilibria); linked as wout_scan60.nc
WOUT="<ARCHIVE_ROOT>/equilibrium_QA/wout_scan60.nc"
B_MIN=4.347266396149512
B_MAX=6.215299894983738
PY=$HOME/.conda/envs/firm3d_revisions/bin/python
module load cray-hdf5 cray-netcdf
K=$1
BCRIT=$($PY -c "import numpy as np; b=np.linspace($B_MIN,$B_MAX,40); print(' '.join(repr(float(x)) for x in b[8*$K:8*$K+8]))")
echo "chunk=$K Bcrit=$BCRIT nodes=$SLURM_JOB_NODELIST start=$(date)"
for BC in $BCRIT; do
  D=$HERE/Bcrit_$(printf '%.4f' $BC); mkdir -p $D; cd $D; ln -sf "$WOUT" wout_scan60.nc
  srun -N 1 -n 128 -c 1 --exact $PY -u $SCRIPT wout_scan60.nc $BC > $HERE/logs/Bcrit_$(printf '%.4f' $BC).log 2>&1 &
done
wait
echo "end=$(date)"
