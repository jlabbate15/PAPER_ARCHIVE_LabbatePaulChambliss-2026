#!/bin/bash
#SBATCH --job-name=b0_Bscan40
#SBATCH --nodes=8
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --time=0:30:00
#SBATCH --output=<ARCHIVE_ROOT>/Bscan40_beta_0/logs/Bscan_%j.out
# EP loss fraction vs B_crit for the beta=0 low-shear SQuID (Fig. 13b), as in Fig. 6(a):
# 40 B_crit evenly spaced from the global min|B| to the global max|B| (4.518867 .. 7.806329 T,
# from the DESC equilibrium; not archived), 1000 particles per B_crit initialized in the fusion birth
# distribution, t_max = 0.1 s, resolution 48 (unmodified defaults of
# fusion_distribution_classification_fig6a.py), firm3d = firm3d_revisions/firm3d.
# Usage: sbatch run_Bscan.slurm <chunk 0..4>   -> B_crit indices 8*chunk .. 8*chunk+7, one per node.
# Each Bcrit_<x>/<stem>_loss_fraction_vs_Bcrit.txt holds one row: Bcrit, loss_count, loss_fraction.
HERE=<ARCHIVE_ROOT>/Bscan40_beta_0
SCRIPT=<ARCHIVE_ROOT>/firm3d_loss_fraction/fusion_distribution_classification_fig6a.py
WOUT=EQUILIBRIUM_wout.nc  # REDACTED for archive: path to the (non-public) VMEC wout file
B_MIN=4.51886718458979
B_MAX=7.806329072506026
PY=$HOME/.conda/envs/firm3d_revisions/bin/python
module load cray-hdf5 cray-netcdf
K=$1
BCRIT=$($PY -c "import numpy as np; b=np.linspace($B_MIN,$B_MAX,40); print(' '.join(repr(float(x)) for x in b[8*$K:8*$K+8]))")
echo "chunk=$K Bcrit=$BCRIT nodes=$SLURM_JOB_NODELIST start=$(date)"
for BC in $BCRIT; do
  T=$(printf '%.4f' $BC); D=$HERE/Bcrit_$T; mkdir -p $D; cd $D; ln -sf "$WOUT" .
  srun -N 1 -n 128 -c 1 --exact $PY -u $SCRIPT $(basename $WOUT) $BC > $HERE/logs/Bcrit_$T.log 2>&1 &
done
wait
echo "end=$(date)"
