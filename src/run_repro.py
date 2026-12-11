"""Reproduce the synthetic-data part of the main table: KL(approx || exact) for
2LS, S-2LS, SD-2LS at tau in {0.05, 0.1, 0.2}, C = 1024, 1000 queries, 3 seeds.

Saves per-(query, cluster) statistics so later analyses reuse them.
Usage: python run_repro.py balanced 42 [noise]
"""
import os
import sys
import time
import json
import numpy as np
from data import load_or_make, kmeans_assign
from twols import ClusterIndex, cluster_log_weights, cluster_kl

C, NQ, TAUS, BATCH = 1024, 1000, [0.05, 0.1, 0.2], 16
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main(kind, seed, noise="gaussian"):
    tag = f"{kind}_{noise}_s{seed}"
    t0 = time.time()
    X = load_or_make(kind, seed, noise=noise)
    asgn = kmeans_assign(X, C, seed=seed, cache_key=tag)
    print(f"[{tag}] data+kmeans {time.time()-t0:.0f}s", flush=True)
    idx = ClusterIndex(X, asgn, C)
    qi = np.random.default_rng(seed).choice(len(X), NQ, replace=False)
    Q = X[qi]
    res = {"tag": tag, "C": C, "nq": NQ, "by_tau": {}}
    stats = {}
    for tau in TAUS:
        keys = ["logZ", "m1", "m2", "n"]
        acc = {k: [] for k in keys}
        for b in range(0, NQ, BATCH):
            st = idx.cluster_stats(Q[b:b + BATCH], tau, mask_pos=idx.pos[qi[b:b + BATCH]])
            for k in keys:
                acc[k].append(st[k])
        st = {k: np.concatenate(v).astype(np.float64) for k, v in acc.items()}
        row = {}
        for m in ["2ls", "s2ls", "sd2ls"]:
            kl = cluster_kl(cluster_log_weights(m, st, tau), st["logZ"])
            row[m] = dict(mean=float(kl.mean()), std=float(kl.std()),
                          median=float(np.median(kl)), per_query=kl.tolist())
        res["by_tau"][str(tau)] = row
        stats[f"tau{tau}"] = np.stack([st[k] for k in keys])
        print(f"[{tag}] tau={tau} " + "  ".join(f"{m}={row[m]['mean']:.4g}" for m in row)
              + f"  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"repro_{tag}.json"), "w") as f:
        json.dump(res, f)
    np.savez_compressed(os.path.join(OUT, "..", "data", f"stats_{tag}.npz"),
                        counts=idx.counts, **stats)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *(sys.argv[3:4] or []))
