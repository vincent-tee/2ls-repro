"""Evaluate the pre-registered modification (see HYPOTHESIS.md) from saved stats.

H-S-2LS(m)  : S-2LS weights, top-m clusters (by S-2LS weight) replaced by exact log Z_c
H-SD-2LS(m) : same with an SD-2LS tail (ablation)
Trunc(m)    : exact softmax restricted to the same top-m clusters (compute-matched baseline)

FLOPs for the cluster-selection stage, per query:
  S-2LS  C*d     SD-2LS  C*d + C*d^2     H-*(m)  (C*d [+ C*d^2 for SD tail]) + d * sum_{head} n_c
Usage: python run_hybrid.py <tag> [<tag> ...]
"""
import os
import sys
import json
import numpy as np
from scipy.special import logsumexp
from twols import cluster_log_weights, cluster_kl

D, C = 100, 1024
MS = [1, 2, 4, 8, 16, 32, 64, 96, 128]
HERE = os.path.dirname(__file__)


def head_mask(score, m):
    top = np.argpartition(-score, m - 1, axis=1)[:, :m]
    mask = np.zeros_like(score, dtype=bool)
    np.put_along_axis(mask, top, True, axis=1)
    return mask


def evaluate(tag):
    z = np.load(os.path.join(HERE, "..", "data", f"stats_{tag}.npz"))
    counts = z["counts"]
    out = {"tag": tag, "ms": MS, "by_tau": {}}
    for key in [k for k in z.files if k.startswith("tau")]:
        tau = float(key[3:])
        logZ, m1, m2, n = z[key]
        st = dict(logZ=logZ, m1=m1, m2=m2, n=n)
        lw = {m: cluster_log_weights(m, st, tau) for m in ["s2ls", "sd2ls"]}
        row = {"s2ls": cluster_kl(lw["s2ls"], logZ).tolist(),
               "sd2ls": cluster_kl(lw["sd2ls"], logZ).tolist(),
               "flops": {"s2ls": C * D, "sd2ls": C * D + C * D * D},
               "h_s2ls": {}, "h_sd2ls": {}, "trunc": {}, "head_flops": {}}
        logZtot = logsumexp(logZ, axis=1)
        for m in MS:
            mask = head_mask(lw["s2ls"], m)
            for name, base in [("h_s2ls", lw["s2ls"]), ("h_sd2ls", lw["sd2ls"])]:
                hyb = np.where(mask, logZ, base)
                row[name][m] = cluster_kl(hyb, logZ).tolist()
            # truncated: KL(trunc || exact) = -log(head mass)
            head_logZ = logsumexp(np.where(mask, logZ, -np.inf), axis=1)
            row["trunc"][m] = (logZtot - head_logZ).tolist()
            row["head_flops"][m] = float((D * (mask * counts[None, :]).sum(1)).mean())
        out["by_tau"][str(tau)] = row
        summ = "  ".join(f"m={m}:{np.mean(row['h_s2ls'][m]):.3g}" for m in [4, 32, 96])
        print(f"[{tag}] tau={tau} S={np.mean(row['s2ls']):.4g} SD={np.mean(row['sd2ls']):.4g} H-S {summ}",
              flush=True)
    with open(os.path.join(HERE, "..", "results", f"hybrid_{tag}.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        evaluate(t)
