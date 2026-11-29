#!/bin/bash
#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -J island_target
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Stage 2: dense seeding around one resonance.
# usage: sbatch --export=ALL,E=1.0,B=6.4,SMIN=0.3,SMAX=0.4,TAG=q5[,NS=64,NETA=4,NMAPS=800] target.slurm
cd /pscratch/sd/j/jlabbate/codes/firm3d_revisions/firm3d/examples/trapped_map/island_search
source env.sh
srun -n 256 -c 1 --cpu-bind=threads python -u run_map.py --E $E --Bcrit $B --mode target \
     --smin $SMIN --smax $SMAX --ns ${NS:-64} --neta ${NETA:-4} --Nmaps ${NMAPS:-800} \
     --tag $TAG ${TMAX:+--tmax $TMAX} ${BOOZMN:+--boozmn $BOOZMN} 2>&1 | grep -v -i warn
python plot_target.py $(ls -t out/*_target_${TAG}.npz | head -1) ${PQ:+--pq $PQ}
