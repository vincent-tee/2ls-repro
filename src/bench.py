"""Wall-clock latency of the cluster-selection stage + one sample, per query.
Run with OMP_NUM_THREADS / OPENBLAS_NUM_THREADS set to fix the thread count.

SD-2LS uses full-rank per-cluster covariances via one GEMV on vec(Σ_c) · vec(q q^T),
the fastest exact formulation we know. H-S-2LS(m) scans the m head clusters exactly.
Usage: python bench.py balanced_gaussian_s42 [n_queries]
"""
import os
import sys
import time
import json
import numpy as np
from scipy.special import logsumexp
from data import load_or_make, kmeans_assign
from twols import ClusterIndex

C, TAU = 1024, 0.1


def main(tag, nq=200):
    kind, noise, s = tag.split("_")
    seed = int(s[1:])
    X = load_or_make(kind, seed, noise=noise)
    idx = ClusterIndex(X, kmeans_assign(X, C, seed=seed, cache_key=tag), C)
    V, off, d = idx.V, idx.offsets, X.shape[1]
    means = idx.means.astype(np.float32)
    logn = np.log(np.maximum(idx.counts, 1)).astype(np.float32)
    covs = np.zeros((C, d, d), dtype=np.float32)
    for c in range(C):
        blk = V[off[c]:off[c + 1]].astype(np.float64)
        if len(blk) > 1:
            r = blk - blk.mean(0)
            covs[c] = (r.T @ r / len(blk)).astype(np.float32)
    covs_flat = covs.reshape(C, d * d)
    rng = np.random.default_rng(0)
    Q = X[rng.choice(len(X), nq, replace=False)].astype(np.float32)

    def sample_within(c, q):
        lg = V[off[c]:off[c + 1]] @ q / TAU
        p = np.exp(lg - lg.max()); p /= p.sum()
        return off[c] + rng.choice(len(p), p=p)

    def pick(lw):
        p = np.exp(lw - lw.max()); p /= p.sum()
        return rng.choice(C, p=p)

    def s2ls(q):
        return sample_within(pick(logn + means @ q / TAU), q)

    def sd2ls(q):
        qq = np.outer(q, q).ravel()
        return sample_within(pick(logn + means @ q / TAU + covs_flat @ qq / (2 * TAU * TAU)), q)

    def h_s2ls(q, m):
        lw = logn + means @ q / TAU
        head = np.argpartition(-lw, m - 1)[:m]
        for c in head:
            lw[c] = logsumexp(V[off[c]:off[c + 1]] @ q / TAU)
        return sample_within(pick(lw), q)

    def h_s2ls_fast(q, m):
        # same estimator; no SciPy per block, blocks processed in cluster-offset order
        lw = logn + means @ q / TAU
        head = np.sort(np.argpartition(-lw, m - 1)[:m])
        inv = np.float32(1.0 / TAU)
        for c in head:
            s = V[off[c]:off[c + 1]] @ q
            s *= inv
            mx = s.max()
            lw[c] = mx + np.log(np.exp(s - mx).sum())
        return sample_within(pick(lw), q)

    def timeit(fn):
        for q in Q[:10]:
            fn(q)
        t = time.perf_counter()
        for q in Q:
            fn(q)
        return (time.perf_counter() - t) / len(Q) * 1e3

    res = {"tag": tag, "threads": os.environ.get("OMP_NUM_THREADS", "default"),
           "ms_per_query": {"s2ls": timeit(s2ls), "sd2ls": timeit(sd2ls)}}
    for m in [4, 16, 32, 64, 96, 128]:
        res["ms_per_query"][f"h_s2ls_{m}"] = timeit(lambda q: h_s2ls(q, m))
        res["ms_per_query"][f"h_s2ls_fast_{m}"] = timeit(lambda q: h_s2ls_fast(q, m))
    res["covariance_storage_MB"] = covs.nbytes / 1e6
    print(json.dumps(res, indent=1))
    with open(os.path.join(os.path.dirname(__file__), "..", "results", f"bench_{tag}_t{res['threads']}.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
