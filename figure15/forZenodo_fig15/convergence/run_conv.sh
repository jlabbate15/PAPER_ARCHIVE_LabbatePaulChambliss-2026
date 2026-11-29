#!/bin/bash
#SBATCH -C gpu
#SBATCH --gpus-per-node=4
#SBATCH -o logs/%x_%j.out
# Convergence scan for ../simulation/fig15_collisions.py (unmodified) over the field-interpolation
# grid (res^3) and the guiding-center tolerance. One GPU per run, <=4 runs per node.
# Written for NERSC Perlmutter (A100 GPU nodes); add your own allocation with -A.
#
# Submit from this folder (convergence/):
#   sbatch -A <account> -N <nodes> -q <qos> -t <time> -J <name> run_conv.sh "tag:res:tol" ...
# e.g. the baseline (= the Fig. 15 data) plus the 32^3 runs at tol 1e-8 on one node:
#   sbatch -A <account> -N 1 -q regular -t 01:00:00 -J conv_base run_conv.sh \
#       scan60:48:1e-8 scan62:48:1e-8 scan60:32:1e-8 scan62:32:1e-8
#
# Environment: set PYTHON to the interpreter of an environment with FIRM3D installed
# (default: python on PATH). Set FIRM3D_DIR to the FIRM3D git checkout to log its commit.
# Each run writes runs/res<res>_tol<tol>/{fig15_collisions_<tag>.npz,<tag>.log}.
module unload cray-hdf5-parallel 2>/dev/null; module load cudatoolkit cray-hdf5 cray-netcdf
export PYTHONNOUSERSITE=1
PY=${PYTHON:-python}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
SCRIPT=$HERE/../simulation/fig15_collisions.py
mkdir -p $HERE/logs
$PY -c 'import firm3d, firm3dpp; print(firm3d.__file__, firm3dpp.__file__)'
[ -n "$FIRM3D_DIR" ] && git -C "$FIRM3D_DIR" rev-parse HEAD
md5sum $SCRIPT; nvidia-smi -L; echo "start $(date)"
for spec in "$@"; do
  IFS=: read tag res tol <<< "$spec"
  D=$HERE/runs/res${res}_tol${tol}; mkdir -p $D; cd $D
  srun -N 1 -n 1 -c 32 --gpus=1 --exact $PY -u $SCRIPT --boozmn $HERE/../equilibria/boozmn_${tag}.nc \
       --tag $tag --resolution $res --tol $tol > $D/${tag}.log 2>&1 &
done
wait
echo "end $(date)"
