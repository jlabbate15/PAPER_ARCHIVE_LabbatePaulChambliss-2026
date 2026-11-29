#!/bin/bash
#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -J run_nb
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Execute comparison notebooks on a compute node (DESC at high num_rho/num_eta
# can exceed login-node memory).  usage: sbatch --export=ALL,NBS="a.ipynb b.ipynb" run_notebooks.slurm
cd /pscratch/sd/j/jlabbate/codes/DESC_TrappedRes/island_benchmarks/precise_qh
module load python >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate firm3d_revisions
for nb in $NBS; do
  srun --exact -n 1 -c 64 jupyter nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.timeout=3000 "$nb" 2>&1 > logs/nb_$(basename $nb .ipynb)_${SLURM_JOB_ID}.log 2>&1 &
done
wait
