export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR=$SCRATCH/.mplconfig; mkdir -p $MPLCONFIGDIR
export PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE
module load python >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate firm3d_revisions
