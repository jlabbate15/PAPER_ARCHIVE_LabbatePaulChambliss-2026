"""Fill the Gamma_c caches of GammaC_sum_rho_vs_Bcrit_beta.ipynb in parallel (desc-env).

One DESC process handles about 6 surfaces in 35 s, and batching surfaces inside a process
(surf_batch_size > 1) is not faster. So the work is split into tasks of
(equilibrium, block of RHO_CHUNK surfaces) and each task runs in its own worker process.
The blocks are joined into the same .npz files that gamma_c.load_or_compute writes, so the
notebook loads them without recomputing anything. Surfaces are independent (surf_batch_size=1
in both cases), so the blocks give the same numbers as one call on all surfaces.

Caches that already exist and match are skipped. The 40-point beta = 0 scan needs the global
min/max |B| from the beta = 0 run, so it starts once that equilibrium is done.

    python proxy_tools/gamma_c_parallel.py --workers 32      # 1 node: see run_gamma_c_parallel.slurm
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from proxy_tools import gamma_c  # noqa: E402  (numpy only until setup())

# Must match the Settings cell of GammaC_sum_rho_vs_Bcrit_beta.ipynb
EQ_DIR = "<EQUILIBRIUM_DIR>"
STEM = "EQUILIBRIUM"
BETAS = [0, 0.002, 0.004, 0.006, 0.008, 0.01]
OUT_DIR = os.path.join(gamma_c.DESC_PATH, "gammaC_reviews", "data")
RHO = np.linspace(0, 1, 60 + 1)[1:]
BCRIT = np.linspace(4.5, 7.8, 20)
NUM_ALPHA = 20
GC_TAG = f"_alpha{NUM_ALPHA}"


def eq_stem(b):
    return STEM if b == 0 else f"{STEM}_{b}"


_EQ = {}


def _init(threads):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["OMP_NUM_THREADS"] = str(threads)
    gamma_c.setup()


def _task(eq_path, rho, Bcrit, alpha):
    from desc.equilibrium import Equilibrium

    if eq_path not in _EQ:
        _EQ[eq_path] = Equilibrium.load(eq_path)
    t = time.time()
    out = gamma_c.compute(_EQ[eq_path], rho, Bcrit, alpha=alpha)
    return out, time.time() - t


def _cache_ok(cache, rho, Bcrit, alpha):
    if not os.path.isfile(cache):
        return False
    d = np.load(cache)
    return (all(k in d for k in gamma_c._KEYS) and "alpha" in d
            and d["Bcrit"].shape == Bcrit.shape and np.allclose(d["Bcrit"], Bcrit)
            and d["rho"].shape == rho.shape and np.allclose(d["rho"], rho)
            and d["alpha"].shape == alpha.shape and np.allclose(d["alpha"], alpha))


class _Job:
    """One cache file, filled block by block."""

    def __init__(self, name, cache, eq_path, Bcrit, rho_chunk):
        self.name, self.cache, self.eq_path, self.Bcrit = name, cache, eq_path, Bcrit
        self.blocks = [RHO[i:i + rho_chunk] for i in range(0, len(RHO), rho_chunk)]
        self.parts = [None] * len(self.blocks)

    def submit(self, pool, alpha):
        return {pool.submit(_task, self.eq_path, r, self.Bcrit, alpha): (self, i)
                for i, r in enumerate(self.blocks)}

    def add(self, i, out):
        self.parts[i] = out
        if all(p is not None for p in self.parts):
            res = {k: np.concatenate([p[k] for p in self.parts], axis=0) for k in gamma_c._KEYS}
            np.savez(self.cache, rho=RHO, Bcrit=self.Bcrit, alpha=ALPHA, **res)
            return res
        return None


ALPHA = gamma_c.field_lines(NUM_ALPHA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8, help="worker processes (default 8)")
    ap.add_argument("--threads", type=int, default=4, help="OMP_NUM_THREADS per worker (default 4)")
    ap.add_argument("--rho-chunk", type=int, default=5, help="surfaces per task (default 5)")
    args = ap.parse_args()

    eq_files = {b: os.path.join(EQ_DIR, f"{eq_stem(b)}.h5") for b in BETAS}
    for b, f in eq_files.items():
        if not os.path.isfile(f):
            sys.exit(f"missing {f}: run the notebook's conversion cell first")

    jobs = []
    for b in BETAS:
        cache = os.path.join(OUT_DIR, f"{eq_stem(b)}_Gamma_c_Bcrit{GC_TAG}.npz")
        if _cache_ok(cache, RHO, BCRIT, ALPHA):
            print(f"beta={b}: cache exists, skipped", flush=True)
        else:
            jobs.append(_Job(f"beta={b}", cache, eq_files[b], BCRIT, args.rho_chunk))
    cache40 = os.path.join(OUT_DIR, f"{eq_stem(0)}_Gamma_c_Bcrit40{GC_TAG}.npz")
    beta0 = os.path.join(OUT_DIR, f"{eq_stem(0)}_Gamma_c_Bcrit{GC_TAG}.npz")

    def bcrit40(res0):
        return np.linspace(res0["min_B"].min(), res0["max_B"].max(), 40)

    def job40(res0):
        B40 = bcrit40(res0)
        if _cache_ok(cache40, RHO, B40, ALPHA):
            print("Bcrit40 beta=0: cache exists, skipped", flush=True)
            return None
        return _Job("Bcrit40 beta=0", cache40, eq_files[0], B40, args.rho_chunk)

    t0 = time.time()
    ctx = mp.get_context("spawn")  # fresh JAX in every worker
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init,
                             initargs=(args.threads,)) as pool:
        pending = {}
        for j in jobs:
            pending.update(j.submit(pool, ALPHA))
        if not any(j.cache == beta0 for j in jobs):  # beta = 0 already cached
            j = job40(dict(np.load(beta0)))
            if j is not None:
                jobs.append(j)
                pending.update(j.submit(pool, ALPHA))
        while pending:
            fut = next(as_completed(pending))
            job, i = pending.pop(fut)
            out, dt = fut.result()
            res = job.add(i, out)
            print(f"[{time.time()-t0:6.0f}s] {job.name} block {i+1}/{len(job.blocks)} ({dt:.0f}s)", flush=True)
            if res is not None:
                print(f"[{time.time()-t0:6.0f}s] wrote {job.cache}", flush=True)
                if job.cache == beta0:
                    j = job40(res)
                    if j is not None:
                        jobs.append(j)
                        pending.update(j.submit(pool, ALPHA))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
