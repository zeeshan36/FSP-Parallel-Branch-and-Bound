# FSP GPU Branch-and-Bound Benchmark Suite

GPU-accelerated lower-bound evaluation for the Permutation Flow Shop Scheduling Problem (FSP), implemented in Python/Numba. Reproduces and extends Gmys et al. (2020) on modern hardware (NVIDIA A100, 128-core AMD EPYC 7763).

**Platform tested:** TACC Lonestar6 · NVIDIA A100-PCIE-40GB · 128-core AMD EPYC 7763 · Python 3.9.7

---

## Repository Structure

```
fsp-gpu-bnb/
├── fsp_benchmark.py          # Main benchmark: unit tests + Experiment A (speedup)
├── fsp_benchmark_part2.py    # Experiment B (thread scaling) + Experiment C (GPU transfer)
├── fsp_benchmark.slurm       # SLURM job script for fsp_benchmark.py
├── fsp_benchmark_part2.slurm           # SLURM job script for fsp_benchmark_part2.py
├── benchmark_results.json    # Output from fsp_benchmark.py
├── fsp_benchmark_part2.json  # Output from fsp_benchmark_part2.py
├── fsp_benchmark.log         # Stdout log from Experiment A
├── fsp_benchmark_part2.log   # Stdout log from Experiments B & C
└── README.md
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python  | 3.9.7   | Runtime |
| NumPy   | 2.0.2   | Array operations |
| Numba   | 0.60.0  | `@njit` CPU-MT kernel + `@cuda.jit` GPU kernel |
| CUDA    | 11.x+   | GPU execution (A100 tested) |

Install via conda (recommended on HPC):

```bash
conda create -n fsp python=3.9 numpy numba cudatoolkit -c conda-forge -y
conda activate fsp
```

Or via pip (ensure CUDA drivers are already installed):

```bash
pip install numpy==2.0.2 "numba==0.60.0"
```

---

## Quick Start (Local / Interactive)

```bash
# Clone and enter repo
git clone https://github.com/yourname/fsp-gpu-bnb.git
cd fsp-gpu-bnb

# Activate environment
conda activate fsp

# Run full benchmark suite (unit tests + Experiment A)
python fsp_benchmark.py

# Run thread scaling + GPU transfer breakdown (Experiments B & C)
python fsp_benchmark_part2.py
```

Results are saved automatically:
- `benchmark_results.json` — all timings and speedup ratios from Experiment A
- `fsp_benchmark_part2.json` — thread scaling and H2D/Kernel/D2H breakdown

---

## Running on TACC Lonestar6 (SLURM)

### Module Setup

Add to your `~/.bashrc` or load manually before submitting:

```bash
module load gcc/11.2.0
module load cuda/11.4
module load python3/3.9.7
```

### Experiment A — Main Benchmark (`fsp_benchmark.py`)

**`fsp_benchmark.slurm`:**

```bash
#!/bin/bash
#SBATCH -J fsp_benchmark
#SBATCH -o fsp_benchmark.log
#SBATCH -e fsp_benchmark.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128                    # 128 CPU cores for CPU-MT baseline
#SBATCH --mem=64G
#SBATCH -t 04:00:00               # 4-hour wall time (safe for all 20 benchmarks)
#SBATCH -p gpu-a100               # A100 partition on LS6
#SBATCH --gres=gpu:1

module load gcc/11.2.0 cuda/11.4 python3/3.9.7
conda activate fsp

python fsp_benchmark.py
```

Submit:

```bash
sbatch fsp_benchmark.slurm
```

**Expected wall time:** ~25 minutes (all 4 instances × 5 pool sizes × 3 modes + unit tests).

### Experiment B & C — Thread Scaling + GPU Transfer (`fsp_benchmark_part2.py`)

**`fsp_benchmark_part2.slurm`:**

```bash
#!/bin/bash
#SBATCH -J fsp_part2
#SBATCH -o fsp_benchmark_part2.log
#SBATCH -e fsp_benchmark_part2.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:1

module load gcc/11.2.0 cuda/11.4 python3/3.9.7
conda activate fsp

python fsp_benchmark_part2.py
```

Submit:

```bash
sbatch fsp_benchmark_part2.slurm
```

**Expected wall time:** ~10 minutes (thread scaling for 200×20 at pool=262,144 + transfer breakdown at all 5 pool sizes).

---

## What Each Script Does

### `fsp_benchmark.py` — Experiment A

**Phase 1: Unit Tests** (5 jobs × 3 machines, pool=16)

| Test | Checks |
|------|--------|
| T1 CPU-ST | LB values are non-negative integers |
| T2 CPU-MT | Exact match with CPU-ST across all 16 nodes |
| T3 GPU    | Exact match with CPU-ST across all 16 nodes (0 mismatches) |
| T4 Validity | LB=9 ≤ known optimal=9 for the test instance |

**Phase 2: Benchmarks**

Sweeps 4 instance sizes × 5 pool sizes × 3 modes:

- **Instances:** 20×20, 50×20, 100×20, 200×20
- **Pool sizes:** 4,096 / 8,192 / 32,768 / 131,072 / 262,144
- **Modes:** GPU (`@cuda.jit`), CPU-MT (`@njit(parallel=True)`, 128 threads), CPU-ST (`@njit`, 1 thread)

Each data point runs the full LB evaluation kernel on randomly generated processing times using a fixed random seed for reproducibility. Speedup ratios `gpu_vs_st`, `gpu_vs_mt`, `mt_vs_st` are logged and written to `benchmark_results.json`.

> **Pool format:** Pool sizes are structured as `(B × 256)` blocks, e.g., pool=4,096 → 16×256. This matches the GPU thread-block layout where each block processes 256 nodes.

### `fsp_benchmark_part2.py` — Experiments B & C

**Experiment B — CPU Thread Scaling**

Fixed instance (200×20), fixed pool (262,144). Sweeps thread counts: 1, 2, 4, 8, 16, 32, 64, 128. Sets `numba.set_num_threads(t)` before each run. Reports wall time, speedup, and parallel efficiency `= speedup / t × 100%`.

**Experiment C — GPU Transfer Breakdown**

Fixed instance (200×20), sweeps all 5 pool sizes. Uses `cuda.event_record()` to separately time:
1. Host-to-Device (H2D) memory transfer
2. Kernel execution
3. Device-to-Host (D2H) memory transfer

Reports each phase in milliseconds and kernel fraction `= kernel / total`.

---

## Configuration

Key constants at the top of each script (edit before running):

### `fsp_benchmark.py`

```python
INSTANCES   = [(20,20), (50,20), (100,20), (200,20)]  # (n_jobs, n_machines)
POOL_SIZES  = [4096, 8192, 32768, 131072, 262144]
RANDOM_SEED = 42
BLOCK_SIZE  = 256       # CUDA threads per block — match GPU warp size multiple
REPEATS     = 3         # Number of timed repetitions per data point (median reported)
```

### `fsp_benchmark_part2.py`

```python
THREAD_COUNTS     = [1, 2, 4, 8, 16, 32, 64, 128]
SCALING_INSTANCE  = (200, 20)
SCALING_POOL      = 262144
TRANSFER_INSTANCE = (200, 20)
TRANSFER_POOLS    = [4096, 8192, 32768, 131072, 262144]
```

---

## GPU Kernel Design Notes

### Dual Adaptive Kernel Strategy

The GPU kernel selects its memory strategy at runtime based on instance size:

| Condition | Strategy | Why |
|-----------|----------|-----|
| `n ≤ 50`  | PTM + JM in shared memory | Both matrices fit in 48 KB L1; zero global reads during pair evaluation |
| `n > 50`  | PTM in registers only | JM too large for shared memory; register-resident PTM avoids bank conflicts |

This is the primary improvement over Gmys et al. (2020), which used a single strategy for all instance sizes.

### Thread Layout

```
Grid:  ceil(pool_size / BLOCK_SIZE) blocks
Block: BLOCK_SIZE (256) threads
Each thread: evaluates LB for exactly 1 node
             runs C(m,2) = m(m−1)/2 Johnson pair evaluations serially
```

For the 20-machine instances: 190 pair evaluations per thread, fully serial within each thread. Parallelism is across nodes, not within a node.

---

## Output Files

### `benchmark_results.json`

```json
{
  "metadata": {
    "python": "3.9.7", "numpy": "2.0.2", "numba": "0.60.0",
    "gpu": "NVIDIA A100-PCIE-40GB", "cpu_cores": 128,
    "timestamp": "2026-04-06T10:19:32"
  },
  "results": [
    {
      "instance": "20x20", "pool": 4096,
      "gpu_s": 0.002509, "mt_s": 0.001365, "st_s": 0.091911,
      "gpu_vs_st": 36.63, "gpu_vs_mt": 0.54, "mt_vs_st": 67.33,
      "mismatches": 0
    }
  ]
}
```

### `fsp_benchmark_part2.json`

```json
{
  "thread_scaling": [
    {"threads": 1,   "time_s": 44.529, "speedup": 1.00,  "efficiency": 100.0},
    {"threads": 128, "time_s": 0.543,  "speedup": 81.97, "efficiency": 64.0}
  ],
  "transfer_breakdown": [
    {"pool": 4096,   "h2d_ms": 0.99,  "kernel_ms": 31.23,  "d2h_ms": 0.10, "kernel_pct": 96.6},
    {"pool": 262144, "h2d_ms": 11.30, "kernel_ms": 191.15, "d2h_ms": 0.59, "kernel_pct": 94.1}
  ]
}
```

---

## Reproducing Paper Results

The benchmark uses randomly generated processing times (not Taillard instances) for the LB kernel experiments, consistent with isolating computational throughput rather than problem-specific pruning. To reproduce the exact numbers in the report:

1. Use `RANDOM_SEED = 42` (default)
2. Run on a node with exactly 1 A100 GPU and ≥ 64 CPU cores
3. Ensure no other GPU workloads are active (`nvidia-smi` should show 0% GPU utilization before launch)
4. Numba JIT warm-up is included automatically — the first call compiles the kernel; timing starts on the second call

> **Note on run-to-run variance:** GPU timing at small pool sizes (4,096–8,192) can vary ±15% due to PCIe transfer jitter. The `REPEATS = 3` setting takes the median to reduce noise. Large pool results (≥ 131,072) are stable to within ±2%.

---

## Known Limitations

- **Python heapq bottleneck:** The full B&B is bottlenecked by Python heap operations, not LB evaluation. The GPU advantage observed in isolated kernel benchmarks does not translate to end-to-end speedup under the Python runtime. A C/C++ host implementation (as in Gmys et al. 2020) is required for end-to-end GPU advantage.
- **No Taillard instance parser built-in:** Scripts generate random instances by default. To use official Taillard benchmarks, replace the instance generator with a parser reading from `http://mistic.heig-vd.ch/taillard/problemes.dir/ordonnancement.dir/`.
- **Single GPU only:** Multi-GPU support is not implemented.
- **Windows:** Untested. Scripts are designed for Linux/HPC environments.

---

## Reference

Gmys, J., Mezmaz, M., Melab, N., & Tuyttens, D. (2020). *A computationally efficient Branch-and-Bound algorithm for the permutation flow-shop scheduling problem*. European Journal of Operational Research, 284(3), 814–833. https://doi.org/10.1016/j.ejor.2020.01.039
