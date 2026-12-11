"""Brute-force checks of the vectorised implementation on a small problem."""
import numpy as np
from scipy.special import logsumexp
from twols import ClusterIndex, cluster_log_weights, cluster_kl


def test_against_bruteforce():
    rng = np.random.default_rng(0)
    N, d, C, tau = 3000, 8, 20, 0.1
    X = rng.standard_normal((N, d)).astype(np.float32) * 0.3
    asgn = rng.integers(0, C, N)
    idx = ClusterIndex(X, asgn, C)
    qi = np.array([5, 17, 999])
    Q = X[qi]
    st = idx.cluster_stats(Q, tau, mask_pos=idx.pos[qi])
    for b, q_orig in enumerate(qi):
        q = X[q_orig].astype(np.float64)
        s = X.astype(np.float64) @ q
        keep = np.arange(N) != q_orig
        logp = np.full(N, -np.inf)
        logp[keep] = s[keep] / tau - logsumexp(s[keep] / tau)
        for method in ["2ls", "s2ls", "sd2ls"]:
            lw = np.empty(C)
            for c in range(C):
                m = (asgn == c) & keep
                xs = X[m].astype(np.float64)
                mu = xs.mean(0)
                cov = (xs - mu).T @ (xs - mu) / m.sum()
                base = q @ mu / tau
                lw[c] = {"2ls": base, "s2ls": np.log(m.sum()) + base,
                         "sd2ls": np.log(m.sum()) + base + q @ cov @ q / (2 * tau ** 2)}[method]
            logPc = lw - logsumexp(lw)
            logp_hat = np.full(N, -np.inf)
            for c in range(C):
                m = (asgn == c) & keep
                logp_hat[m] = logPc[c] + s[m] / tau - logsumexp(s[m] / tau)
            ph = np.exp(logp_hat)
            kl_item = np.sum(ph[keep] * (logp_hat[keep] - logp[keep]))
            lw_fast = cluster_log_weights(method, {k: v[b:b + 1] for k, v in st.items()}, tau)
            np.testing.assert_allclose(lw_fast[0], lw, rtol=1e-4, atol=1e-4)
            kl_fast = cluster_kl(lw_fast, st["logZ"][b:b + 1])[0]
            np.testing.assert_allclose(kl_fast, kl_item, rtol=1e-4, atol=1e-7)
    print("ok")


if __name__ == "__main__":
    test_against_bruteforce()
