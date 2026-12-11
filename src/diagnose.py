"""Where does SD-2LS's KL come from? Split the per-cluster KL terms
P_hat(c) log(P_hat(c)/P(c)) between 'pure' k-means clusters (>=90% one GMM component)
and 'merged' clusters. Usage: python diagnose.py balanced_gaussian_s42"""
import os
import sys
import json
import numpy as np
from scipy.special import logsumexp
from data import make_gmm
from twols import cluster_log_weights

HERE = os.path.dirname(__file__)


def main(tag):
    kind, noise, s = tag.split("_")
    seed = int(s[1:])
    _, comp = make_gmm(kind, seed, noise=noise)
    a = np.load(os.path.join(HERE, "..", "data", f"{tag}_C1024.npz"))["asgn"]
    C = 1024
    maj = np.zeros(C)
    for c in range(C):
        cc = comp[a == c]
        maj[c] = np.bincount(cc).max() / len(cc) if len(cc) else 1.0
    merged = maj < 0.9
    z = np.load(os.path.join(HERE, "..", "data", f"stats_{tag}.npz"))
    out = {"tag": tag, "n_merged": int(merged.sum()), "by_tau": {}}
    for key in [k for k in z.files if k.startswith("tau")]:
        tau = float(key[3:])
        logZ, m1, m2, n = z[key]
        st = dict(logZ=logZ, m1=m1, m2=m2, n=n)
        row = {}
        for meth in ["s2ls", "sd2ls"]:
            lw = cluster_log_weights(meth, st, tau)
            lph = lw - logsumexp(lw, axis=1, keepdims=True)
            lp = logZ - logsumexp(logZ, axis=1, keepdims=True)
            term = np.exp(lph) * (lph - lp)
            tot = term.sum(1)
            mer = term[:, merged].sum(1)
            # log-error of the cluster weight estimate (before normalisation), pure vs merged
            err = lw - logZ
            row[meth] = dict(kl=float(tot.mean()), kl_from_merged=float(mer.mean()),
                             median_abs_logerr_pure=float(np.median(np.abs(err[:, ~merged]))),
                             median_abs_logerr_merged=float(np.median(np.abs(err[:, merged]))))
        out["by_tau"][str(tau)] = row
        print(tag, tau, json.dumps(row))
    with open(os.path.join(HERE, "..", "results", f"diagnose_{tag}.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
