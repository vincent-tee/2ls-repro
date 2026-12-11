"""Independent reimplementation of two-level softmax (2LS) sampling and its
size- and dispersion-corrected variants, written from the method description in
Bendada & Salha-Galvan, "Two-Level Softmax Sampling Done Right" (NeurIPS 2026).

Target distribution for a query q over N items x_i:
    p(i | q) = exp(q.x_i / tau) / Z,       Z = sum_c Z_c,  Z_c = sum_{i in c} exp(q.x_i / tau)

All two-level samplers pick a cluster c with probability P_hat(c | q) ∝ w_c(q) and
then sample exactly within the cluster, so p_hat(i|q) = P_hat(c|q) * exp(q.x_i/tau) / Z_c.
Consequently

    KL(p_hat || p) = sum_c P_hat(c) [log P_hat(c) - log(Z_c / Z)]

i.e. the item-level KL equals the cluster-level KL. We use that identity throughout.

Cluster log-weights (mu_c = cluster mean, n_c = size, Sigma_c = within-cluster cov):
    2LS     : log w_c = q.mu_c / tau
    S-2LS   : log w_c = log n_c + q.mu_c / tau
    SD-2LS  : log w_c = log n_c + q.mu_c / tau + q^T Sigma_c q / (2 tau^2)

SD-2LS is the second-order cumulant expansion of log Z_c, exact when q.x is
Gaussian within a cluster.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class ClusterIndex:
    """Items sorted by cluster, plus the per-cluster statistics the samplers need."""

    def __init__(self, vectors: np.ndarray, assignments: np.ndarray, n_clusters: int):
        order = np.argsort(assignments, kind="stable")
        self.order = order
        self.V = np.ascontiguousarray(vectors[order], dtype=np.float32)
        self.asgn = assignments[order].astype(np.int64)
        self.C = n_clusters
        self.counts = np.bincount(self.asgn, minlength=n_clusters).astype(np.int64)
        self.nonempty = self.counts > 0
        self.offsets = np.zeros(n_clusters + 1, dtype=np.int64)
        np.cumsum(self.counts, out=self.offsets[1:])
        # starts of non-empty clusters (for reduceat)
        self.starts = self.offsets[:-1][self.nonempty]
        V64 = self.V.astype(np.float64)
        sums = np.add.reduceat(V64, self.starts, axis=0)
        self.means = np.zeros((n_clusters, vectors.shape[1]))
        self.means[self.nonempty] = sums / self.counts[self.nonempty, None]
        # inverse permutation: original index -> sorted position
        self.pos = np.empty_like(order)
        self.pos[order] = np.arange(len(order))

    def cluster_stats(self, Q: np.ndarray, tau: float, mask_pos: np.ndarray | None = None):
        """For a batch of queries Q (B, d) return, per (query, cluster):
            logZ   : exact log Z_c                          (B, C)
            m1     : mean of s = q.x over the cluster          (B, C)
            m2     : mean of s^2 over the cluster              (B, C)
            n      : cluster size after masking                (B, C)
        mask_pos: sorted position of an item to exclude per query (the query itself).
        """
        S = (Q.astype(np.float32) @ self.V.T).astype(np.float64)  # (B, N)
        B = S.shape[0]
        valid = np.ones_like(S, dtype=bool)
        if mask_pos is not None:
            valid[np.arange(B), mask_pos] = False
        L = np.where(valid, S / tau, -np.inf)
        mx = np.maximum.reduceat(L, self.starts, axis=1)  # (B, C_ne)
        mx_full = np.repeat(mx, self.counts[self.nonempty], axis=1)
        e = np.exp(L - mx_full)
        se = np.add.reduceat(e, self.starts, axis=1)
        logZ_ne = mx + np.log(se)
        Sv = np.where(valid, S, 0.0)
        n_ne = np.add.reduceat(valid.astype(np.float64), self.starts, axis=1)
        m1_ne = np.add.reduceat(Sv, self.starts, axis=1) / np.maximum(n_ne, 1)
        m2_ne = np.add.reduceat(Sv * Sv, self.starts, axis=1) / np.maximum(n_ne, 1)

        def full(a, fill):
            out = np.full((B, self.C), fill, dtype=np.float64)
            out[:, self.nonempty] = a
            return out

        return dict(logZ=full(logZ_ne, -np.inf), m1=full(m1_ne, 0.0),
                    m2=full(m2_ne, 0.0), n=full(n_ne, 0.0))


def cluster_log_weights(method: str, st: dict, tau: float) -> np.ndarray:
    """Estimated log Z_c for every (query, cluster). Uses only the cluster mean,
    size and covariance (here obtained through the moment identity
    q^T Sigma_c q = E[s^2] - E[s]^2), never the exact Z_c."""
    n, m1, m2 = st["n"], st["m1"], st["m2"]
    alive = n > 0
    logn = np.where(alive, np.log(np.maximum(n, 1)), -np.inf)
    var = np.maximum(m2 - m1 * m1, 0.0)  # q^T Sigma_c q
    if method == "2ls":
        lw = m1 / tau
    elif method == "s2ls":
        lw = logn + m1 / tau
    elif method == "sd2ls":
        lw = logn + m1 / tau + var / (2 * tau * tau)
    else:
        raise ValueError(method)
    return np.where(alive, lw, -np.inf)


def cluster_kl(log_w: np.ndarray, logZ: np.ndarray) -> np.ndarray:
    """KL(P_hat || P) over clusters, per query. log_w unnormalised estimates."""
    logP_hat = log_w - logsumexp(log_w, axis=1, keepdims=True)
    logP = logZ - logsumexp(logZ, axis=1, keepdims=True)
    P_hat = np.exp(logP_hat)
    term = np.where(P_hat > 0, P_hat * (logP_hat - np.where(np.isfinite(logP), logP, 0.0)), 0.0)
    return term.sum(axis=1)
