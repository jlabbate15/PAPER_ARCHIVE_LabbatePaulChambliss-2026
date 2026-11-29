#!/bin/bash
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -o output/%x_%j.out
# Regenerate the Fig. 15 data: scan60 (with Delta_res) and scan62 (without), 1e5 alphas each,
# collisionless + collisional, 48^3 grid, tol 1e-8, tmax 0.1 s, seed 1000 (the script defaults).
# The two configurations run at the same time, one A100 GPU each (~30 min wall time on Perlmutter).
# Written for NERSC Perlmutter; add your own allocation with -A.
#
# Submit from this folder (simulation/), after `mkdir -p output`:
#   sbatch -A <account> -q regular -t 00:45:00 -J fig15 run_fig15.sh
#
# Environment: set PYTHON to the interpreter of an environment with FIRM3D installed
# (default: python on PATH). Writes output/fig15_collisions_scan6{0,2}.npz and output/scan6{0,2}.log.
module unload cray-hdf5-parallel 2>/dev/null; module load cudatoolkit cray-hdf5 cray-netcdf
export PYTHONNOUSERSITE=1
PY=${PYTHON:-python}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
OUT=$HERE/output; mkdir -p $OUT; cd $OUT
$PY -c 'import firm3d, firm3dpp; print(firm3d.__file__, firm3dpp.__file__)'
nvidia-smi -L; echo "start $(date)"
for tag in scan60 scan62; do
  srun -N 1 -n 1 -c 32 --gpus=1 --exact $PY -u $HERE/fig15_collisions.py \
       --boozmn $HERE/../equilibria/boozmn_${tag}.nc --tag $tag > $OUT/${tag}.log 2>&1 &
done
wait
echo "end $(date)"
