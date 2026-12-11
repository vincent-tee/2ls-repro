"""Synthetic Gaussian-mixture item catalogs, following the paper's description:
N = 1,000,000 items, d = 100, K = 1024 components, isotropic sigma = 0.1,
component means uniform on the unit sphere, vectors not re-normalised.
  balanced   : equal component sizes
  unbalanced : component weights ∝ exp(0.8 * z), z ~ N(0, 1)
Queries are items drawn from the catalog (and masked out of their own softmax).
"""
from __future__ import annotations

import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def make_gmm(kind: str, seed: int, n=1_000_000, d=100, k=1024, sigma=0.1,
             lognormal_sigma=0.8, noise="gaussian"):
    rng = np.random.default_rng(seed)
    means = rng.standard_normal((k, d))
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    if kind == "balanced":
        sizes = np.full(k, n // k, dtype=np.int64)
        sizes[: n - sizes.sum()] += 1
    elif kind == "unbalanced":
        w = np.exp(lognormal_sigma * np.random.default_rng(seed + 1000).standard_normal(k))
        sizes = rng.multinomial(n, w / w.sum())
    else:
        raise ValueError(kind)
    comp = np.repeat(np.arange(k), sizes)
    if noise == "gaussian":
        eps = rng.standard_normal((n, d)).astype(np.float32)
    elif noise == "student3":  # heavy-tailed, rescaled to unit variance per coordinate
        eps = (rng.standard_t(3, size=(n, d)) / np.sqrt(3.0)).astype(np.float32)
    else:
        raise ValueError(noise)
    X = means[comp].astype(np.float32) + sigma * eps
    perm = rng.permutation(n)
    return X[perm], comp[perm]


def load_or_make(kind: str, seed: int, noise="gaussian", **kw):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{kind}_{noise}_s{seed}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode=None)
    X, _ = make_gmm(kind, seed, noise=noise, **kw)
    np.save(path, X)
    return X


def kmeans_assign(X: np.ndarray, C: int, seed: int, niter: int = 25, cache_key: str | None = None):
    import faiss
    path = os.path.join(DATA_DIR, f"{cache_key}_C{C}.npz") if cache_key else None
    if path and os.path.exists(path):
        return np.load(path)["asgn"]
    km = faiss.Kmeans(X.shape[1], C, niter=niter, seed=seed, verbose=False)
    km.train(X)
    _, a = km.index.search(X, 1)
    a = a.ravel().astype(np.int64)
    if path:
        np.savez(path, asgn=a)
    return a
