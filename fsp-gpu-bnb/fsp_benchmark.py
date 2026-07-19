#!/usr/bin/env python3
"""
GPU-Accelerated Branch-and-Bound for Permutation Flow-Shop Scheduling
Benchmark suite: CPU+GPU | CPU Multi-threaded | CPU Single-threaded

Based on: Melab et al., "A GPU-accelerated Branch-and-Bound Algorithm
          for the Flow-Shop Scheduling Problem", IEEE Cluster 2012

Target Platform: TACC Lonestar6 (AMD EPYC 7763 + NVIDIA A100 40GB)
Queue:           gpu-a100 or gpu-a100-dev

EXECUTION ORDER: (1) GPU  (2) CPU Multi-threaded  (3) CPU Single-threaded
"""

import numpy as np
import time
import math
import logging
import sys
import os
import json
import signal
import traceback
from multiprocessing import cpu_count

# Numba imports (GPU + parallel CPU)
from numba import cuda, int32, njit, prange
import numba

# ============================================================
# LOGGING
# ============================================================
LOG_FILE = "fsp_benchmark.log"

def setup_logging(log_file=LOG_FILE):
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger("FSP")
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

logger = logging.getLogger("FSP")

# ============================================================
# CONFIGURATION — matches paper Table II / III
# ============================================================
BENCHMARK_INSTANCES = [(20, 20), (50, 20), (100, 20), (200, 20)]
POOL_SIZES          = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
THREADS_PER_BLOCK   = 256
DEPTH_PCT           = 0.2
SEED                = 42

# Wall-clock timeout per individual benchmark run (hours)
TIMEOUT_HOURS = {"gpu": 2.0, "cpu_mt": 4.0, "cpu_st": 8.0}

# ============================================================
# 1. PROBLEM GENERATION
# ============================================================
def generate_taillard_instance(n, m, seed=SEED):
    """Taillard-style random FSP instance, processing times in [1,99]."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 100, size=(n, m)).astype(np.int32)


def compute_lb_structures(n, m, ptm):
    """
    Pre-compute the six data structures required by the LB function
    (Table I of paper):
      MM  — machine pairs         (num_pairs x 2)
      LM  — lag matrix            (n x num_pairs)
      QM  — tail matrix           (m x n)
      JM  — Johnson sequence      (num_pairs x n)
    Returns (MM, LM, QM, JM, num_pairs).
    """
    num_pairs = (m * (m - 1)) // 2
    MM = np.zeros((num_pairs, 2),    dtype=np.int32)
    LM = np.zeros((n, num_pairs),    dtype=np.int32)
    QM = np.zeros((m, n),            dtype=np.int32)
    JM = np.zeros((num_pairs, n),    dtype=np.int32)

    # QM[k, j] = sum of p[j][k+1..m-1] (tail from machine k+1 onward for job j)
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

            # Johnson's algorithm for pair (u, v) with lags
            job_idx  = np.arange(n)
            times_u  = ptm[:, u] + LM[:, pair_idx]
            times_v  = ptm[:, v] + LM[:, pair_idx]
            mask1    = times_u <= times_v       # BUG-FIX: <= not < (ties go to set1)
            set1     = job_idx[mask1]
            set2     = job_idx[~mask1]
            set1     = set1[np.argsort(times_u[set1])]
            set2     = set2[np.argsort(times_v[set2])[::-1]]
            JM[pair_idx, :] = np.concatenate((set1, set2))
            pair_idx += 1

    return MM, LM, QM, JM, num_pairs


def _build_partial_schedule(n, m, ptm, scheduled_mask):
    """Cumulative machine completion times for the partial schedule."""
    c = np.zeros(m, dtype=np.int32)
    for j in range(n):
        if scheduled_mask[j] == 1:
            c[0] += ptm[j, 0]
            for k in range(1, m):
                c[k] = max(c[k], c[k - 1]) + ptm[j, k]
    return c


def generate_random_pool(n, m, ptm, pool_size, depth_pct=DEPTH_PCT, seed=SEED):
    """Generate `pool_size` random partial schedules at ~depth_pct depth."""
    rng = np.random.default_rng(seed + 100)
    num_scheduled   = max(1, int(n * depth_pct))
    pool_scheduled  = np.zeros((pool_size, n), dtype=np.int8)
    pool_mtimes     = np.zeros((pool_size, m), dtype=np.int32)
    for i in range(pool_size):
        perm = rng.permutation(n)
        pool_scheduled[i, perm[:num_scheduled]] = 1
        pool_mtimes[i] = _build_partial_schedule(n, m, ptm, pool_scheduled[i])
    return pool_scheduled, pool_mtimes


# ============================================================
# 2. GPU KERNELS
# ============================================================
# IMPROVEMENT: Two specialised kernels — the paper recommends
#   placing PTM+JM in shared memory when they fit (<= 48 KB),
#   else only PTM (which always fits up to n=200).
#
# Static shared-array sizes are compile-time constants in Numba.
# Kernel A: n <= 50   ->  s_ptm (50x20,  4 KB)  +  s_jm (190x50, 38 KB)  = 42 KB
# Kernel B: n <= 200  ->  s_ptm (200x20, 16 KB)  only

@cuda.jit
def _lb_kernel_sm_ptm_jm(n, m, num_pairs,
                          ptm, MM, LM, QM, JM,
                          pool_scheduled, pool_mtimes, results):
    """Kernel A: PTM + JM in shared memory (n <= 50, m = 20).
    Memory: PTM=4KB + JM=38KB = 42KB < 48KB shared."""
    s_ptm = cuda.shared.array((50,  20),  int32)   # 4 KB
    s_jm  = cuda.shared.array((190, 50),  int32)   # 38 KB

    tx  = cuda.threadIdx.x
    bw  = cuda.blockDim.x
    idx = cuda.blockIdx.x * bw + tx

    # Cooperative load: PTM
    for i in range(tx, n * m, bw):
        r, c = i // m, i % m
        if r < n and c < m:
            s_ptm[r, c] = ptm[r, c]

    # Cooperative load: JM
    for i in range(tx, num_pairs * n, bw):
        r, c = i // n, i % n
        if r < num_pairs and c < n:
            s_jm[r, c] = JM[r, c]

    cuda.syncthreads()

    if idx < pool_scheduled.shape[0]:
        max_lb = int32(0)
        for p in range(num_pairs):
            u   = MM[p, 0];  v = MM[p, 1]
            t_u = pool_mtimes[idx, u]
            t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = s_jm[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += s_ptm[job, u]
                    val  = t_u + LM[job, p]        # LM stays in global — see paper Sec.IV-B
                    if val > t_v:
                        t_v = val
                    t_v += s_ptm[job, v]
            # add minimum tail over unscheduled jobs on machine v
            min_tail        = int32(2147483647)
            has_unscheduled = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail:
                        min_tail = tail
                    has_unscheduled = True
            if has_unscheduled:
                t_v += min_tail
            if t_v > max_lb:
                max_lb = t_v
        results[idx] = max_lb


@cuda.jit
def _lb_kernel_sm_ptm_only(n, m, num_pairs,
                            ptm, MM, LM, QM, JM,
                            pool_scheduled, pool_mtimes, results):
    """Kernel B: only PTM in shared memory (n <= 200, m = 20).
    JM accessed from global memory (L1 cache helps here).
    Memory: PTM=16KB < 48KB shared."""
    s_ptm = cuda.shared.array((200, 20), int32)   # 16 KB

    tx  = cuda.threadIdx.x
    bw  = cuda.blockDim.x
    idx = cuda.blockIdx.x * bw + tx

    for i in range(tx, n * m, bw):
        r, c = i // m, i % m
        if r < n and c < m:
            s_ptm[r, c] = ptm[r, c]
    cuda.syncthreads()

    if idx < pool_scheduled.shape[0]:
        max_lb = int32(0)
        for p in range(num_pairs):
            u   = MM[p, 0];  v = MM[p, 1]
            t_u = pool_mtimes[idx, u]
            t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]                     # global memory
                if pool_scheduled[idx, job] == 0:
                    t_u += s_ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v:
                        t_v = val
                    t_v += s_ptm[job, v]
            min_tail        = int32(2147483647)
            has_unscheduled = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail:
                        min_tail = tail
                    has_unscheduled = True
            if has_unscheduled:
                t_v += min_tail
            if t_v > max_lb:
                max_lb = t_v
        results[idx] = max_lb


def _launch_gpu(n, m, num_pairs,
                d_ptm, d_MM, d_LM, d_QM, d_JM,
                d_sched, d_mtimes, d_results, pool_size):
    """Select and launch the appropriate GPU kernel based on problem size."""
    blocks = (pool_size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    if n <= 50:
        _lb_kernel_sm_ptm_jm[blocks, THREADS_PER_BLOCK](
            n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
            d_sched, d_mtimes, d_results)
    else:
        _lb_kernel_sm_ptm_only[blocks, THREADS_PER_BLOCK](
            n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
            d_sched, d_mtimes, d_results)


# ============================================================
# 3. CPU — SINGLE THREADED  (Numba @njit)
# ============================================================
@njit(cache=True)
def compute_lb_cpu_st(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      pool_scheduled, pool_mtimes, pool_size):
    """Single-threaded LB evaluation — Numba JIT compiled."""
    results = np.zeros(pool_size, dtype=np.int32)
    for idx in range(pool_size):
        max_lb = np.int32(0)
        for p in range(num_pairs):
            u   = MM[p, 0];  v = MM[p, 1]
            t_u = pool_mtimes[idx, u]
            t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v:
                        t_v = val
                    t_v += ptm[job, v]
            min_tail        = np.int32(2147483647)
            has_unscheduled = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail:
                        min_tail = tail
                    has_unscheduled = True
            if has_unscheduled:
                t_v += min_tail
            if t_v > max_lb:
                max_lb = t_v
        results[idx] = max_lb
    return results


# ============================================================
# 4. CPU — MULTI-THREADED  (Numba @njit parallel + prange)
# ============================================================
@njit(parallel=True, cache=True)
def compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      pool_scheduled, pool_mtimes, pool_size):
    """
    Multi-threaded LB evaluation.
    Uses Numba prange which spawns OS threads bypassing Python GIL.
    Thread count controlled via NUMBA_NUM_THREADS env var (set to all cores).
    """
    results = np.zeros(pool_size, dtype=np.int32)
    for idx in prange(pool_size):
        max_lb = np.int32(0)
        for p in range(num_pairs):
            u   = MM[p, 0];  v = MM[p, 1]
            t_u = pool_mtimes[idx, u]
            t_v = pool_mtimes[idx, v]
            for k in range(n):
                job = JM[p, k]
                if pool_scheduled[idx, job] == 0:
                    t_u += ptm[job, u]
                    val  = t_u + LM[job, p]
                    if val > t_v:
                        t_v = val
                    t_v += ptm[job, v]
            min_tail        = np.int32(2147483647)
            has_unscheduled = False
            for k in range(n):
                if pool_scheduled[idx, k] == 0:
                    tail = QM[v, k]
                    if tail < min_tail:
                        min_tail = tail
                    has_unscheduled = True
            if has_unscheduled:
                t_v += min_tail
            if t_v > max_lb:
                max_lb = t_v
        results[idx] = max_lb
    return results


# ============================================================
# 5. TIMEOUT WRAPPER  (SIGALRM — Linux / TACC only)
# ============================================================
class _BenchTimeout(Exception):
    pass

def run_with_timeout(func, args, timeout_hours, label=""):
    """
    Run func(*args) with a hard wall-clock timeout using SIGALRM (Linux).
    Returns (result, error_msg).  error_msg is None on success.
    Falls back to unlimited run if SIGALRM unavailable (Windows).
    """
    timeout_sec = int(timeout_hours * 3600)

    if hasattr(signal, "SIGALRM"):
        def _handler(signum, frame):
            raise _BenchTimeout()
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout_sec)
        try:
            result = func(*args)
            signal.alarm(0)
            return result, None
        except _BenchTimeout:
            return None, f"More than {timeout_hours:.1f} hour(s)"
        except Exception:
            return None, f"Error:\n{traceback.format_exc()}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        # Windows fallback — no timeout enforcement
        try:
            return func(*args), None
        except Exception:
            return None, f"Error:\n{traceback.format_exc()}"


# ============================================================
# 6. INDIVIDUAL BENCHMARK RUNNERS
# ============================================================
def _bench_gpu(n, m, pool_size, seed):
    ptm = generate_taillard_instance(n, m, seed)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(n, m, ptm)
    sched, mtimes = generate_random_pool(n, m, ptm, pool_size, seed=seed)

    if not cuda.is_available():
        raise RuntimeError("CUDA not available on this node")

    d_ptm    = cuda.to_device(ptm)
    d_MM     = cuda.to_device(MM)
    d_LM     = cuda.to_device(LM)
    d_QM     = cuda.to_device(QM)
    d_JM     = cuda.to_device(JM)
    d_sched  = cuda.to_device(sched)
    d_mtimes = cuda.to_device(mtimes)
    d_res    = cuda.device_array(pool_size, dtype=np.int32)

    # warmup pass (JIT compilation + GPU warm-up)
    _launch_gpu(n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                d_sched, d_mtimes, d_res, pool_size)
    cuda.synchronize()

    t0 = time.perf_counter()
    _launch_gpu(n, m, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                d_sched, d_mtimes, d_res, pool_size)
    cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return elapsed, d_res.copy_to_host()


def _bench_cpu_mt(n, m, pool_size, seed):
    ptm = generate_taillard_instance(n, m, seed)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(n, m, ptm)
    sched, mtimes = generate_random_pool(n, m, ptm, pool_size, seed=seed)

    ws = min(16, pool_size)
    compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      sched[:ws], mtimes[:ws], ws)

    t0 = time.perf_counter()
    res = compute_lb_cpu_mt(n, m, num_pairs, ptm, MM, LM, QM, JM,
                            sched, mtimes, pool_size)
    return time.perf_counter() - t0, res


def _bench_cpu_st(n, m, pool_size, seed):
    ptm = generate_taillard_instance(n, m, seed)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(n, m, ptm)
    sched, mtimes = generate_random_pool(n, m, ptm, pool_size, seed=seed)

    ws = min(16, pool_size)
    compute_lb_cpu_st(n, m, num_pairs, ptm, MM, LM, QM, JM,
                      sched[:ws], mtimes[:ws], ws)

    t0 = time.perf_counter()
    res = compute_lb_cpu_st(n, m, num_pairs, ptm, MM, LM, QM, JM,
                            sched, mtimes, pool_size)
    return time.perf_counter() - t0, res


# ============================================================
# 7. UNIT TESTS
# ============================================================
def _compute_makespan(ptm, perm):
    """Exact makespan via DP for a complete permutation schedule."""
    n, m = ptm.shape
    c = np.zeros((n + 1, m + 1), dtype=np.int64)
    for i, job in enumerate(perm):
        for k in range(m):
            c[i + 1][k + 1] = max(c[i][k + 1], c[i + 1][k]) + int(ptm[job, k])
    return int(c[n][m])


def run_unit_tests():
    """
    Small-problem unit tests run BEFORE any benchmark.
    Checks:
      T1 — CPU ST returns correct shape / non-negative values
      T2 — CPU MT matches CPU ST exactly
      T3 — GPU matches CPU ST (zero mismatches expected)
      T4 — LB is a valid lower bound (LB <= optimal makespan for tiny instance)
    Returns True iff all applicable tests pass.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 1: UNIT TESTS  (5 jobs x 3 machines, pool=16)")
    logger.info("=" * 60)

    N, M, PS = 5, 3, 16
    ptm_test = np.array([[3, 7, 2],
                          [5, 3, 6],
                          [4, 5, 1],
                          [2, 8, 4],
                          [6, 2, 3]], dtype=np.int32)
    MM, LM, QM, JM, num_pairs = compute_lb_structures(N, M, ptm_test)
    sched_t, mtimes_t = generate_random_pool(N, M, ptm_test, PS,
                                             depth_pct=0.4, seed=1)
    all_pass = True
    res_st   = None

    # T1: CPU single-threaded
    try:
        res_st = compute_lb_cpu_st(N, M, num_pairs, ptm_test,
                                   MM, LM, QM, JM, sched_t, mtimes_t, PS)
        assert res_st.shape == (PS,) and np.all(res_st >= 0)
        logger.info(f"  [PASS] T1 CPU-ST  results={res_st.tolist()}")
    except Exception as e:
        logger.error(f"  [FAIL] T1 CPU-ST: {e}")
        all_pass = False

    # T2: CPU multi-threaded matches ST
    try:
        res_mt = compute_lb_cpu_mt(N, M, num_pairs, ptm_test,
                                   MM, LM, QM, JM, sched_t, mtimes_t, PS)
        assert res_st is not None and np.array_equal(res_mt, res_st),             f"MT!=ST: {res_mt.tolist()} vs {res_st.tolist()}"
        logger.info(f"  [PASS] T2 CPU-MT  matches CPU-ST exactly")
    except Exception as e:
        logger.error(f"  [FAIL] T2 CPU-MT: {e}")
        all_pass = False

    # T3: GPU matches ST
    if cuda.is_available():
        try:
            d_ptm    = cuda.to_device(ptm_test)
            d_MM     = cuda.to_device(MM)
            d_LM     = cuda.to_device(LM)
            d_QM     = cuda.to_device(QM)
            d_JM     = cuda.to_device(JM)
            d_sched  = cuda.to_device(sched_t)
            d_mtimes = cuda.to_device(mtimes_t)
            d_res    = cuda.device_array(PS, dtype=np.int32)
            _launch_gpu(N, M, num_pairs, d_ptm, d_MM, d_LM, d_QM, d_JM,
                        d_sched, d_mtimes, d_res, PS)
            cuda.synchronize()
            res_gpu     = d_res.copy_to_host()
            mismatches  = int(np.sum(res_gpu != res_st)) if res_st is not None else -1
            if mismatches == 0:
                logger.info(f"  [PASS] T3 GPU     matches CPU-ST exactly")
            else:
                logger.warning(f"  [WARN] T3 GPU: {mismatches} mismatches — check kernel logic")
                all_pass = False
        except Exception as e:
            logger.error(f"  [FAIL] T3 GPU: {e}\n{traceback.format_exc()}")
            all_pass = False
    else:
        logger.info("  [SKIP] T3 GPU     (CUDA not available on this node)")

    # T4: LB validity — LB must not exceed the optimal makespan
    try:
        N3, M3 = 3, 3
        ptm3   = np.array([[1, 2, 3], [3, 2, 1], [2, 3, 2]], dtype=np.int32)
        MM3, LM3, QM3, JM3, np3 = compute_lb_structures(N3, M3, ptm3)
        s3     = np.zeros((1, N3), dtype=np.int8)
        mt3    = np.zeros((1, M3), dtype=np.int32)
        lb3    = compute_lb_cpu_st(N3, M3, np3, ptm3, MM3, LM3, QM3, JM3, s3, mt3, 1)[0]
        from itertools import permutations
        opt    = min(_compute_makespan(ptm3, list(p)) for p in permutations(range(N3)))
        assert lb3 <= opt, f"LB={lb3} > opt={opt} — invalid lower bound!"
        logger.info(f"  [PASS] T4 LB validity  LB={lb3} <= optimal={opt}")
    except Exception as e:
        logger.error(f"  [FAIL] T4 LB validity: {e}")
        all_pass = False

    logger.info(f"Unit Tests: {'ALL PASSED' if all_pass else 'SOME FAILED'}")
    logger.info("=" * 60)
    return all_pass


# ============================================================
# 8. BENCHMARK ORCHESTRATOR
# ============================================================
def run_benchmarks():
    """
    Execution order per paper: GPU first (fastest), then CPU-MT, then CPU-ST.
    Each run is isolated — one failure does NOT block the rest.
    """
    results   = {}
    num_cores = cpu_count()

    for (n, m) in BENCHMARK_INSTANCES:
        ikey = f"{n}x{m}"
        results[ikey] = {}
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"INSTANCE: {n} jobs x {m} machines")
        logger.info("=" * 60)

        for pool_size in POOL_SIZES:
            pkey      = str(pool_size)
            rec       = {}
            results[ikey][pkey] = rec
            blk_label = f"{pool_size // THREADS_PER_BLOCK}x{THREADS_PER_BLOCK}"
            logger.info(f"  Pool {pool_size:>8}  ({blk_label})")

            # ---------- 1. GPU ----------
            logger.info(f"    [1/3] GPU   timeout={TIMEOUT_HOURS['gpu']:.0f}h ...")
            outcome, err = run_with_timeout(_bench_gpu, (n, m, pool_size, SEED),
                                            TIMEOUT_HOURS["gpu"])
            if err:
                rec["gpu"] = {"time": None, "status": err}
                logger.warning(f"    [GPU]  {err}")
            else:
                t_gpu, res_gpu = outcome
                rec["gpu"] = {"time": round(t_gpu, 6), "status": "ok"}
                logger.info(f"    [GPU]  {t_gpu:.6f}s")

            # ---------- 2. CPU multi-threaded ----------
            logger.info(f"    [2/3] CPU-MT ({num_cores} cores)  "
                        f"timeout={TIMEOUT_HOURS['cpu_mt']:.0f}h ...")
            outcome, err = run_with_timeout(_bench_cpu_mt, (n, m, pool_size, SEED),
                                            TIMEOUT_HOURS["cpu_mt"])
            if err:
                rec["cpu_mt"] = {"time": None, "status": err}
                logger.warning(f"    [MT]   {err}")
            else:
                t_mt, res_mt = outcome
                rec["cpu_mt"] = {"time": round(t_mt, 6), "status": "ok"}
                logger.info(f"    [MT]   {t_mt:.6f}s")
                # cross-validate GPU vs MT if both succeeded
                if rec["gpu"]["status"] == "ok":
                    mm = int(np.sum(res_gpu != res_mt))
                    logger.info(f"    [VAL]  GPU vs MT mismatches: {mm}")
                    rec["gpu_mt_mismatches"] = mm

            # ---------- 3. CPU single-threaded ----------
            logger.info(f"    [3/3] CPU-ST  timeout={TIMEOUT_HOURS['cpu_st']:.0f}h ...")
            outcome, err = run_with_timeout(_bench_cpu_st, (n, m, pool_size, SEED),
                                            TIMEOUT_HOURS["cpu_st"])
            if err:
                rec["cpu_st"] = {"time": None, "status": err}
                logger.warning(f"    [ST]   {err}")
            else:
                t_st, _ = outcome
                rec["cpu_st"] = {"time": round(t_st, 6), "status": "ok"}
                logger.info(f"    [ST]   {t_st:.6f}s")

            # ---------- Speedups ----------
            t_g = rec.get("gpu",    {}).get("time")
            t_m = rec.get("cpu_mt", {}).get("time")
            t_s = rec.get("cpu_st", {}).get("time")
            if t_g and t_s:
                rec["speedup_gpu_vs_st"] = round(t_s / t_g, 2)
            if t_g and t_m:
                rec["speedup_gpu_vs_mt"] = round(t_m / t_g, 2)
            if t_m and t_s:
                rec["speedup_mt_vs_st"]  = round(t_s / t_m, 2)

            parts = []
            for k in ("speedup_gpu_vs_st", "speedup_gpu_vs_mt", "speedup_mt_vs_st"):
                if k in rec:
                    parts.append(f"{k.split('speedup_')[1]}={rec[k]:.2f}x")
            if parts:
                logger.info("    [SPD]  " + "  ".join(parts))

    return results


def print_results_table(results):
    logger.info("")
    logger.info("=" * 90)
    logger.info("BENCHMARK RESULTS SUMMARY")
    logger.info("=" * 90)
    hdr = (f"{'Instance':<10} {'Pool':>8}  {'GPU(s)':>10}  "
           f"{'CPU-MT(s)':>12}  {'CPU-ST(s)':>12}  {'GPU/ST':>8}  {'GPU/MT':>8}")
    logger.info(hdr)
    logger.info("-" * 90)

    def _fmt(rec, key):
        d = rec.get(key, {})
        if d.get("time") is not None:
            return f"{d['time']:.4f}"
        st = d.get("status", "N/A")
        return (st[:12] if st else "N/A")

    def _sp(rec, key):
        v = rec.get(key)
        return f"{v:.2f}x" if v else "N/A"

    for ikey, pool_data in results.items():
        for pkey, rec in pool_data.items():
            row = (f"{ikey:<10} {pkey:>8}  "
                   f"{_fmt(rec,'gpu'):>10}  "
                   f"{_fmt(rec,'cpu_mt'):>12}  "
                   f"{_fmt(rec,'cpu_st'):>12}  "
                   f"{_sp(rec,'speedup_gpu_vs_st'):>8}  "
                   f"{_sp(rec,'speedup_gpu_vs_mt'):>8}")
            logger.info(row)
    logger.info("=" * 90)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    setup_logging(LOG_FILE)
    logger = logging.getLogger("FSP")

    logger.info("FSP GPU Branch-and-Bound Benchmark Suite")
    logger.info(f"Python   : {sys.version.split()[0]}")
    logger.info(f"NumPy    : {np.__version__}")
    logger.info(f"Numba    : {numba.__version__}")
    logger.info(f"CUDA     : {cuda.is_available()}")
    if cuda.is_available():
        dev = cuda.get_current_device()
        logger.info(f"GPU      : {dev.name}")
    logger.info(f"CPU cores: {cpu_count()}")
    logger.info(f"Numba threads: {numba.get_num_threads()}")

    # Phase 1 — unit tests (abort on failure)
    if not run_unit_tests():
        logger.error("Unit tests FAILED — aborting benchmarks.")
        sys.exit(1)

    # Phase 2 — benchmarks
    logger.info("")
    logger.info("PHASE 2: BENCHMARKS")
    results = run_benchmarks()

    # Save JSON results
    out_json = "benchmark_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved -> {out_json}")

    # Print summary table
    print_results_table(results)
    logger.info("Done.")
