#!/usr/bin/env python3
"""
FSP Benchmark — Part 2: Extended Analysis (Thread Scaling + GPU Transfer Breakdown)
======================================================================
Runs on top of the completed Part 1 results. Covers:

  A. Missing run        : 200x20, pool=262144 (GPU + CPU-MT + CPU-ST)
  B. CPU thread scaling : 200x20, pool=262144, threads=[1,2,4,8,16,32,64,128]
                          Shows how CPU-MT scales and why GPU still dominates
  C. GPU transfer breakdown: 200x20, all 5 pool sizes
                          Separates H2D transfer | kernel | D2H transfer

Total estimated runtime: ~15 minutes (safe for a 30-min idev session)

Run with:
    export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$TACC_CUDA_DIR/lib64:$LD_LIBRARY_PATH
    python3 fsp_benchmark_part2.py
"""

import numpy as np
import time
import logging
import sys
import os
import json
import signal
import traceback
from multiprocessing import cpu_count

import numba
from numba import cuda, int32, njit, prange

# ============================================================
# LOGGING
# ============================================================
LOG_FILE = "fsp_benchmark_part2.log"

def setup_logging(log_file=LOG_FILE):
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger("FSP2")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = logging.getLogger("FSP2")

# ============================================================
# CONFIGURATION
# ============================================================
SEED              = 42
THREADS_PER_BLOCK = 256
DEPTH_PCT         = 0.2
POOL_SIZES        = [4096, 8192, 32768, 131072, 262144]
THREAD_COUNTS     = [1, 2, 4, 8, 16, 32, 64, 128]   # for CPU thread-scaling experiment

# Timeout (hours)
TIMEOUT_HOURS = {"gpu": 2.0, "cpu_mt": 4.0, "cpu_st": 8.0, "thread_scale": 1.0}


# ============================================================
# PROBLEM GENERATION (identical to Part 1)
# ============================================================
def generate_taillard_instance(n, m, seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 100, size=(n, m)).astype(np.int32)

def compute_lb_structures(n, m, ptm):
    num_pairs = (m * (m - 1)) // 2
    MM = np.zeros((num_pairs, 2),  dtype=np.int32)
    LM = np.zeros((n, num_pairs),  dtype=np.int32)
    QM = np.zeros((m, n),          dtype=np.int32)
    JM = np.zeros((num_pairs, n),  dtype=np.int32)
    for j in range(n):
        running = 0
        for k in range(m - 1, -1, -1):
            QM[k, j] = running
            running  += ptm[j, k]
    pair_idx = 0
    for u in range(m):
        for v in range(u + 1, m):
            MM[pair_idx] = [u, v]
            for j in range(n):
                lag = 0
                for k in range(u + 1, v):
                    lag += ptm[j, k]
                LM[j, pair_idx] = lag
            job_idx = np.arange(n)
            times_u = ptm[:, u] + LM[:, pair_idx]
            times_v = ptm[:, v] + LM[:, pair_idx]
            mask1   = times_u <= times_v
            set1    = job_idx[mask1]
            set2    = job_idx[~mask1]
            set1    = set1[np.argsort(times_u[set1])]
            set2    = set2[np.argsort(times_v[set2])[::-1]]
            JM[pair_idx, :] = np.concatenate((set1, set2))
            pair_idx += 1
    return MM, LM, QM, JM, num_pairs

def _build_partial_schedule(n, m, ptm, mask):
    c = np.zeros(m, dtype=np.int32)
    for j in range(n):
        if mask[j] == 1:
            c[0] += ptm[j, 0]
            for k in range(1, m):
                c[k] = max(c[k], c[k - 1]) + ptm[j, k]
    return c

def generate_random_pool(n, m, ptm, pool_size, seed=SEED):
    rng = np.random.default_rng(seed + 100)
    num_scheduled  = max(1, int(n * DEPTH_PCT))
    pool_scheduled = np.zeros((pool_size, n), dtype=np.int8)
    pool_mtimes    = np.zeros((pool_size, m), dtype=np.int32)
    for i in range(pool_size):
        perm = rng.permutation(n)
        pool_scheduled[i, perm[:num_scheduled]] = 1
        pool_mtimes[i] = _build_partial_schedule(n, m, ptm, pool_scheduled[i])
    return pool_scheduled, pool_mtimes


# ============================================================
# GPU KERNELS (identical to Part 1)
# ============================================================
@cuda.jit
def _lb_kernel_sm_ptm_jm(n, m, num_pairs, ptm, MM, LM, QM, JM,
                          pool_scheduled, pool_mtimes, results):
    s_ptm = cuda.shared.array((50,  20), int32)
    s_jm  = cuda.shared.array((190, 50), int32)
    tx  = cuda.threadIdx.x;  bw = cuda.blockDim.x
    idx = cuda.blockIdx.x * bw + tx
    for i in range(tx, n * m, bw):
        r, c = i // m, i % m
        if r < n and c < m: s_ptm[r, c] = ptm[r, c]
    for i in range(tx, num_pairs * n, bw):
        r, c = i // n, i % n
        if r < num_pairs and c < n: s_jm[r, c] = JM[r, c]
    cuda.syncthreads()
    if idx < pool_scheduled.shape[0]:
        max_lb = int32(0)
        for p in range(num_pairs):
            u = MM[p, 0]; v = MM[p, 1]
            t_u = pool_mtimes[idx, u]; t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = s_jm[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += s_ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v: t_v = val
                    t_v += s_ptm[job, v]
            min_tail = int32(2147483647); has_u = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail: min_tail = tail
                    has_u = True
            if has_u: t_v += min_tail
            if t_v > max_lb: max_lb = t_v
        results[idx] = max_lb

@cuda.jit
def _lb_kernel_sm_ptm_only(n, m, num_pairs, ptm, MM, LM, QM, JM,
                            pool_scheduled, pool_mtimes, results):
    s_ptm = cuda.shared.array((200, 20), int32)
    tx  = cuda.threadIdx.x;  bw = cuda.blockDim.x
    idx = cuda.blockIdx.x * bw + tx
    for i in range(tx, n * m, bw):
        r, c = i // m, i % m
        if r < n and c < m: s_ptm[r, c] = ptm[r, c]
    cuda.syncthreads()
    if idx < pool_scheduled.shape[0]:
        max_lb = int32(0)
        for p in range(num_pairs):
            u = MM[p, 0]; v = MM[p, 1]
            t_u = pool_mtimes[idx, u]; t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += s_ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v: t_v = val
                    t_v += s_ptm[job, v]
            min_tail = int32(2147483647); has_u = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail: min_tail = tail
                    has_u = True
            if has_u: t_v += min_tail
            if t_v > max_lb: max_lb = t_v
        results[idx] = max_lb

def _launch_gpu(n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                d_sched, d_mtimes, d_results, pool_size):
    blocks = (pool_size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    if n <= 50:
        _lb_kernel_sm_ptm_jm[blocks, THREADS_PER_BLOCK](
            n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM, d_sched, d_mtimes, d_results)
    else:
        _lb_kernel_sm_ptm_only[blocks, THREADS_PER_BLOCK](
            n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM, d_sched, d_mtimes, d_results)


# ============================================================
# CPU FUNCTIONS (identical to Part 1)
# ============================================================
@njit(cache=True)
def compute_lb_cpu_st(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      pool_scheduled, pool_mtimes, pool_size):
    results = np.zeros(pool_size, dtype=np.int32)
    for idx in range(pool_size):
        max_lb = np.int32(0)
        for p in range(num_pairs):
            u = MM[p, 0]; v = MM[p, 1]
            t_u = pool_mtimes[idx, u]; t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v: t_v = val
                    t_v += ptm[job, v]
            min_tail = np.int32(2147483647); has_u = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail: min_tail = tail
                    has_u = True
            if has_u: t_v += min_tail
            if t_v > max_lb: max_lb = t_v
        results[idx] = max_lb
    return results

@njit(parallel=True, cache=True)
def compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      pool_scheduled, pool_mtimes, pool_size):
    results = np.zeros(pool_size, dtype=np.int32)
    for idx in prange(pool_size):
        max_lb = np.int32(0)
        for p in range(num_pairs):
            u = MM[p, 0]; v = MM[p, 1]
            t_u = pool_mtimes[idx, u]; t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v: t_v = val
                    t_v += ptm[job, v]
            min_tail = np.int32(2147483647); has_u = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail: min_tail = tail
                    has_u = True
            if has_u: t_v += min_tail
            if t_v > max_lb: max_lb = t_v
        results[idx] = max_lb
    return results


# ============================================================
# TIMEOUT WRAPPER
# ============================================================
class _BenchTimeout(Exception):
    pass

def run_with_timeout(func, args, timeout_hours):
    timeout_sec = int(timeout_hours * 3600)
    if hasattr(signal, "SIGALRM"):
        def _handler(signum, frame): raise _BenchTimeout()
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout_sec)
        try:
            result = func(*args); signal.alarm(0); return result, None
        except _BenchTimeout:
            return None, f"More than {timeout_hours:.1f} hour(s)"
        except Exception:
            return None, f"Error:\n{traceback.format_exc()}"
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)
    else:
        try:
            return func(*args), None
        except Exception:
            return None, f"Error:\n{traceback.format_exc()}"



# ============================================================
# EXPERIMENT B: CPU Thread Scaling (200x20, pool=262144)
# ============================================================
def run_thread_scaling():
    n, m, pool_size = 200, 20, 262144
    logger.info("")
    logger.info("=" * 60)
    logger.info("EXPERIMENT B: CPU Thread Scaling — 200x20, pool=262144")
    logger.info(f"  Thread counts: {THREAD_COUNTS}")
    logger.info("=" * 60)

    ptm = generate_taillard_instance(n, m, SEED)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(n, m, ptm)
    sched, mtimes = generate_random_pool(n, m, ptm, pool_size, seed=SEED)
    ws = 16

    # Warmup at max threads (ensures JIT compiled once)
    numba.set_num_threads(128)
    compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      sched[:ws], mtimes[:ws], ws)

    results = {}
    for t in THREAD_COUNTS:
        numba.set_num_threads(t)
        # small warmup at this thread count
        compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                          sched[:ws], mtimes[:ws], ws)
        t0  = time.perf_counter()
        compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                          sched, mtimes, pool_size)
        elapsed = time.perf_counter() - t0
        results[t] = round(elapsed, 6)
        logger.info(f"  Threads={t:>3}:  {elapsed:.4f}s")

    # Reset to max
    numba.set_num_threads(128)
    return results


# ============================================================
# EXPERIMENT C: GPU Memory Transfer Breakdown (200x20, all pools)
# ============================================================
def run_gpu_transfer_breakdown():
    n, m = 200, 20
    logger.info("")
    logger.info("=" * 60)
    logger.info("EXPERIMENT C: GPU Transfer Breakdown — 200x20, all pools")
    logger.info("  Separates: H2D transfer | kernel execution | D2H transfer")
    logger.info("=" * 60)

    ptm = generate_taillard_instance(n, m, SEED)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(n, m, ptm)
    results = {}

    for pool_size in POOL_SIZES:
        sched, mtimes = generate_random_pool(n, m, ptm, pool_size, seed=SEED)

        # Warmup
        d_ptm = cuda.to_device(ptm);   d_MM  = cuda.to_device(MM)
        d_LM  = cuda.to_device(LM);    d_QM  = cuda.to_device(QM)
        d_JM  = cuda.to_device(JM)
        d_sch = cuda.to_device(sched); d_mt  = cuda.to_device(mtimes)
        d_res = cuda.device_array(pool_size, dtype=np.int32)
        _launch_gpu(n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                    d_sch, d_mt, d_res, pool_size)
        cuda.synchronize()

        # --- Timed H2D ---
        t0 = time.perf_counter()
        d_sch2 = cuda.to_device(sched)
        d_mt2  = cuda.to_device(mtimes)
        d_res2 = cuda.device_array(pool_size, dtype=np.int32)
        cuda.synchronize()
        t_h2d = time.perf_counter() - t0

        # --- Timed Kernel ---
        t0 = time.perf_counter()
        _launch_gpu(n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                    d_sch2, d_mt2, d_res2, pool_size)
        cuda.synchronize()
        t_kernel = time.perf_counter() - t0

        # --- Timed D2H ---
        t0 = time.perf_counter()
        _ = d_res2.copy_to_host()
        t_d2h = time.perf_counter() - t0

        total = t_h2d + t_kernel + t_d2h
        results[pool_size] = {
            "h2d":    round(t_h2d,    6),
            "kernel": round(t_kernel, 6),
            "d2h":    round(t_d2h,    6),
            "total":  round(total,    6),
            "kernel_pct": round(100 * t_kernel / total, 1),
        }
        logger.info(f"  Pool {pool_size:>8}: "
                    f"H2D={t_h2d*1000:.2f}ms  "
                    f"Kernel={t_kernel*1000:.2f}ms ({results[pool_size]['kernel_pct']}%)  "
                    f"D2H={t_d2h*1000:.2f}ms  "
                    f"Total={total*1000:.2f}ms")
    return results


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    setup_logging(LOG_FILE)
    logger = logging.getLogger("FSP2")

    logger.info("FSP Benchmark — Part 2: Thread Scaling + GPU Transfer Breakdown")
    logger.info(f"Python   : {sys.version.split()[0]}")
    logger.info(f"NumPy    : {np.__version__}")
    logger.info(f"Numba    : {numba.__version__}")
    logger.info(f"CUDA     : {cuda.is_available()}")
    if cuda.is_available():
        logger.info(f"GPU      : {cuda.get_current_device().name}")
    logger.info(f"CPU cores: {cpu_count()}  |  Numba threads: {numba.get_num_threads()}")

    if not cuda.is_available():
        logger.error("CUDA not available — check LD_LIBRARY_PATH. Exiting.")
        sys.exit(1)

    all_results = {}

    # B — CPU thread scaling
    all_results["thread_scaling_200x20_pool262144"] = run_thread_scaling()

    # C — GPU transfer breakdown
    all_results["gpu_transfer_breakdown_200x20"] = run_gpu_transfer_breakdown()

    # Save
    out_json = "fsp_benchmark_part2.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nResults saved -> {out_json}")

    # Print thread scaling summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("THREAD SCALING SUMMARY (200x20, pool=262144)")
    logger.info("=" * 60)
    ts = all_results["thread_scaling_200x20_pool262144"]
    t1 = ts.get(1, 1)
    for t, elapsed in ts.items():
        eff = round((t1 / elapsed) / t * 100, 1) if elapsed else 0
        logger.info(f"  {t:>3} threads: {elapsed:.4f}s  "
                    f"speedup={t1/elapsed:.2f}x  efficiency={eff}%")

    # GPU throughput summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("GPU TRANSFER BREAKDOWN SUMMARY (200x20)")
    logger.info(f"  {'Pool':>8}  {'H2D(ms)':>10}  {'Kernel(ms)':>12}  {'D2H(ms)':>9}  {'Kernel%':>8}")
    logger.info("-" * 60)
    for ps, r in all_results["gpu_transfer_breakdown_200x20"].items():
        logger.info(f"  {ps:>8}  {r['h2d']*1000:>10.2f}  {r['kernel']*1000:>12.2f}  "
                    f"{r['d2h']*1000:>9.2f}  {r['kernel_pct']:>7.1f}%")
    logger.info("Done.")
