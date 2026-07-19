#!/bin/bash
# ============================================================
# SLURM job script for TACC Lonestar6 — gpu-a100 queue
# System: AMD EPYC 7763 (128 cores/node) + NVIDIA A100 40GB
#
# Why Lonestar6 (not Stampede3):
#   Stampede3's primary accelerators are Intel Ponte Vecchio
#   (OneAPI/SYCL), which are NOT CUDA-compatible.
#   Lonestar6 has 84 nodes each with 3x NVIDIA A100 GPUs —
#   fully supported by CUDA/Numba.
#
# Submit:   sbatch fsp_benchmark.slurm
# Monitor:  tail -f fsp_benchmark.log
#           squeue -u $USER
# ============================================================

#SBATCH -J fsp_bb_bench                     # job name
#SBATCH -o fsp_bb_%j.out                    # stdout  (%j = job ID)
#SBATCH -e fsp_bb_%j.err                    # stderr
#SBATCH -p gpu-a100                         # partition (use gpu-a100-dev for testing)
#SBATCH -N 1                                # 1 node
#SBATCH -n 1                                # 1 MPI task (not used)
#SBATCH --cpus-per-task=128                 # all 128 cores -> Numba parallel
#SBATCH --gres=gpu:1                        # 1x A100 GPU
#SBATCH -t 24:00:00                         # 24-hour wall clock
#SBATCH -A <YOUR_ALLOCATION>                # REQUIRED: replace with your project ID
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=<YOUR_EMAIL>            # optional

# ---- Modules ----
module reset
module load cuda/12.0
module load python3/3.9.7

# ---- Python virtual environment ----
# Use $SCRATCH (fast I/O, per TACC policy never put venvs on $WORK)
VENV_DIR="$SCRATCH/fsp_env"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating venv at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

pip install --quiet --upgrade pip
pip install --quiet "numpy>=1.24" "numba>=0.58"

# ---- Thread control ----
export NUMBA_NUM_THREADS=128     # use all 128 physical cores for CPU-MT
export OMP_NUM_THREADS=128

# ---- Diagnostics ----
echo "=============================="
echo " FSP Benchmark — TACC Lonestar6"
echo " Start : $(date)"
echo " Node  : $(hostname)"
echo " GPU   : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo " Python: $(python3 --version)"
echo " Numba : $(python3 -c 'import numba; print(numba.__version__)')"
echo "=============================="

# ---- Run (script must be in $WORK or $SCRATCH) ----
cd "$WORK"    # or cd "$SCRATCH" — wherever you uploaded fsp_benchmark.py
python3 fsp_benchmark.py

echo "Finished: $(date)"
