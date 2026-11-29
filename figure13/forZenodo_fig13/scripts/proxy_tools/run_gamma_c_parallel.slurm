#!/bin/bash
#SBATCH --job-name=gc_parallel
#SBATCH --nodes=1
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --time=00:30:00
#SBATCH --output=logs/gamma_c_parallel_%j.out
# Fill the 20-field-line Gamma_c caches of GammaC_sum_rho_vs_Bcrit_beta.ipynb in parallel
# (proxy_tools/gamma_c_parallel.py); the notebook then only loads them.
# Submit from gammaC_reviews/:  sbatch proxy_tools/run_gamma_c_parallel.slurm
module load python
conda activate desc-env
export JAX_PLATFORMS=cpu
cd <GAMMAC_REVIEWS_DIR>
python proxy_tools/gamma_c_parallel.py --workers 32 --threads 4 --rho-chunk 5 2>&1 | grep -v custom_call
echo "exit=${PIPESTATUS[0]} end=$(date)"
