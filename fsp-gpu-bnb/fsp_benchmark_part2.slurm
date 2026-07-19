#!/bin/bash
#------------------------------------------------------------
# FSP Benchmark — Part 2: Extended Analysis
# Lonestar6  |  gpu-a100  |  1 node  |  128 cores  |  1 A100
#------------------------------------------------------------
#SBATCH -J fsp_bb_part2               # job name
#SBATCH -p gpu-a100                   # GPU production queue
#SBATCH -N 1                          # 1 node
#SBATCH -n 1                          # 1 MPI task
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128           # all 128 CPU cores
#SBATCH -t 01:00:00                   # 1 hour — well under 30-min estimate
#SBATCH -A ASC26011          # REQUIRED: replace with your project ID
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=zzeeshan@utexas.edu
#SBATCH -o fsp_bb_part2_%j.out        # stdout
#SBATCH -e fsp_bb_part2_%j.err        # stderr

# -----------------------------------------------------------
# Environment
# -----------------------------------------------------------
module reset
module load cuda/12.0 python3/3.9.7

export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$TACC_CUDA_DIR/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=$TACC_CUDA_DIR
export NUMBA_NUM_THREADS=128
export OMP_NUM_THREADS=128

VENV_DIR=$SCRATCH/fsp_env
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip
    pip install "numpy>=1.24" "numba>=0.58"
else
    source "$VENV_DIR/bin/activate"
fi

echo "Python  : $(python3 --version)"
echo "Numba   : $(python3 -c 'import numba; print(numba.__version__)')"
echo "CUDA    : $(python3 -c 'from numba import cuda; print(cuda.is_available())')"

# -----------------------------------------------------------
# Run Part 2
# -----------------------------------------------------------
cd $WORK
python3 fsp_benchmark_part2.py

echo "Part 2 complete."
