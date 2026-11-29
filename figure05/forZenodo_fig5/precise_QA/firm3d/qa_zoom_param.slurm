#!/bin/bash
#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -t 00:20:00
#SBATCH -J qa_zoom
#SBATCH -o logs/%x_%j.out
# Precise QA zoom run, same settings as qa_zoom.slurm (120 s x 2 eta = {0, pi}, 1500 maps, tmax 0.1).
# usage: sbatch --export=ALL,B=5.6,SMIN=0.3,SMAX=0.5[,E=1.0,NMAPS=1500,TMAX=1e-1] qa_zoom_param.slurm
# output: out/QA_E<E>_B<B>_scan_s<SMIN>-<SMAX>.npz
cd /pscratch/sd/j/jlabbate/codes/firm3d_revisions/firm3d/examples/trapped_map/island_search
source env.sh
srun -n 256 -c 1 --cpu-bind=threads python -u run_map.py --eq qa --E ${E:-1.0} --Bcrit $B --mode scan \
     --smin $SMIN --smax $SMAX --ns 120 --neta 2 --Nmaps ${NMAPS:-1500} --tmax ${TMAX:-1e-1} --tag s${SMIN}-${SMAX} 2>&1 | grep -v -i warn
