# Where two-level softmax sampling breaks, and a cheap fix

An independent reimplementation and stress test of **"Two-Level Softmax Sampling Done Right: Correcting
Bias from Size Imbalance and Dispersion"** (Bendada & Salha-Galvan, NeurIPS 2026,
[arXiv:2610.10483](https://arxiv.org/abs/2610.10483)). This repository contains no code from the
authors' release. Everything here was written from the method's description.

**TL;DR.**
- **The reproduction holds the ranking at mid and high temperature.** Size correction (S-2LS) beats plain 2LS everywhere. The dispersion correction (SD-2LS) gives an 8.8× lower KL at τ = 0.1.
- **SD-2LS's gain collapses at low temperature.** At τ = 0.05 it is no better than S-2LS on a balanced catalog (0.55 vs 0.59 nats).
- **The cause is cluster impurity.** About 10% of k-means clusters merge two mixture components, the Gaussian dispersion term overestimates them, and they account for all of SD-2LS's KL.
- **A pre-registered fix helps at low temperature.** "Exact head + cheap tail" computes the partition function exactly for the top-m clusters. It lowers KL 4–281× at τ = 0.05 on Gaussian catalogs (2.5–3.7× on heavy-tailed ones), at the same single-thread wall-clock as SD-2LS, with no covariance storage.
- **The fix does not win everywhere.** It loses to SD-2LS on the unbalanced catalog at τ = 0.2 (3.3× worse), and of my 4 pre-registered predictions, 2 held (P1, P2), 1 was falsified (P3) and 1 was only partly supported (P4). Details below.

![KL vs cost](results/figure_gaussian.png)

## The problem in one paragraph

Sampling an item from `softmax(q·x_i/τ)` over millions of items costs O(N·d) per query. Two-level
softmax (2LS) clusters the catalog, samples a cluster from a cheap score, then samples exactly inside
the cluster. The paper shows the naive cluster score is biased. It adds `log n_c` (S-2LS) and a
second-order dispersion term `qᵀΣ_c q / 2τ²` (SD-2LS), which is exact when scores within a cluster
are Gaussian. Because sampling inside the cluster is exact in every variant, **KL(approx ‖ exact) equals
the KL between the cluster distributions**. That identity makes evaluation cheap, so all numbers below
are exact KLs over 1,000 queries, not Monte-Carlo estimates.

## 1. Reproduction (synthetic catalogs: N = 1M, d = 100, 1024 Gaussian components, C = 1024 k-means clusters)

KL(approx ‖ exact) in nats, mean ± std over 3 seeds (data, k-means and queries all re-seeded), 1,000 queries each.

| Catalog | τ | 2LS | S-2LS | SD-2LS |
|---|---|---|---|---|
| balanced | 0.05 | 0.870 ± 0.099 | 0.588 ± 0.062 | **0.555 ± 0.052** |
| balanced | 0.1 | 0.440 ± 0.023 | 0.299 ± 0.017 | **0.034 ± 0.004** |
| balanced | 0.2 | 0.150 ± 0.006 | 0.014 ± 0.001 | **0.012 ± 0.001** |
| unbalanced | 0.05 | 0.794 ± 0.085 | 0.681 ± 0.047 | **0.333 ± 0.064** |
| unbalanced | 0.1 | 0.258 ± 0.040 | 0.168 ± 0.018 | **0.036 ± 0.005** |
| unbalanced | 0.2 | 0.174 ± 0.017 | 0.006 ± 0.001 | **0.003 ± 0.000** |

**Comparison with the paper's reported numbers: not done yet.** The paper and its reviews were not
reachable from the environment this was run in. The ranking 2LS > S-2LS > SD-2LS (higher KL = worse)
matches the paper's claim in every cell. Absolute values still need checking against its Table 1.
Correctness of the implementation is checked against a brute-force item-level computation
(`src/test_twols.py`).

## 2. Where it breaks: low temperature × impure clusters

k-means with C equal to the number of mixture components still merges components: 105 of 1,024 clusters
have less than 90% of their items from one component (seed 42). In a merged cluster, `q·x` is bimodal, so the
Gaussian term `var/2τ²` overestimates its mass, and the overestimate grows as 1/τ².
Splitting SD-2LS's KL by cluster type (`src/diagnose.py`, balanced, seed 42):

| τ | SD-2LS KL | from the ~10% merged clusters |
|---|---|---|
| 0.05 | 0.627 | 0.649 (all of it; pure clusters net slightly negative) |
| 0.1 | 0.036 | 0.048 |
| 0.2 | 0.013 | 0.028 |

## 3. The modification (pre-registered in [`HYPOTHESIS.md`](HYPOTHESIS.md), committed before any hybrid code ran)

**Exact head + cheap tail.** Score clusters with S-2LS, compute the exact `log Z_c` for the top-m, and keep
the estimate for the rest. No covariances are stored. The cost is m cluster scans per query, which is
amortized when many samples are drawn per query (sampled-softmax training, negative sampling).

Scorecard against the pre-registered predictions:

| Prediction | Result |
|---|---|
| **P1** beats SD-2LS at matched FLOPs | **Passed on Gaussian data (5/6 cells).** Fails on unbalanced τ = 0.2 (0.0090 vs 0.0027). Extra check, not pre-registered: on heavy-tailed data it wins 6/6 on means, but seed ranges overlap in 4/6, so it would fail the overlap rule there. |
| **P2** beats truncation to the same head | **Passed**, 12/12 cells. At τ = 0.2, truncation's KL is about 100× higher. |
| **P3** dispersion term stops mattering once the head is exact | **Falsified.** With an exact head, an SD tail is 3–180× better than an S tail at τ ≥ 0.1, and mostly worse at τ = 0.05. |
| **P4** gains grow on heavy-tailed clusters | **Partly supported.** SD-2LS's edge over S-2LS shrinks in 4/6 cells. The hybrid's edge over SD-2LS grows at τ ≥ 0.1 but shrinks at τ = 0.05. Seed variance is large. |

**Wall-clock check (stricter than FLOPs).** SD-2LS's covariance term runs as one large BLAS call. Single-threaded
NumPy on this machine: SD-2LS 1.97 ms/query, hybrid m = 32 1.81 ms/query. At that wall-clock-matched
point the hybrid wins 10 of 12 cells (Gaussian + heavy-tailed): 281× and 4.0× at τ = 0.05, 1.2–1.3×
at τ ≥ 0.1 on the balanced catalog. It loses on unbalanced τ = 0.1 (0.94×) and τ = 0.2 (0.30×). With 4 threads, SD-2LS's single GEMV
parallelizes and the hybrid's small scans don't, so parity drops to m ≈ 10.

**Ablation finding (not pre-registered, report as exploratory).** Adding just *one* exact cluster to
SD-2LS cuts KL 6–27× at τ = 0.2 and 1.4–3.5× at τ = 0.1 on Gaussian catalogs, for about 1% extra compute. At τ = 0.05, and on heavy-tailed catalogs, it does not help.

**What I'd tell a practitioner:** no single variant wins everywhere. Below τ ≈ 0.1, or when clusters are
impure, use an exact head with an S tail. At moderate τ with clean clusters, use SD-2LS plus one exact cluster.

## Limitations

- Synthetic data only. The real datasets (GloVe, VK-LSVD, Yambda) and the paper's absolute numbers are not yet checked.
- No GPU or FAISS-level latency engineering. Timings are NumPy on 4 CPU cores and favor whichever path maps to one BLAS call.
- The low-rank Σ_c variant of SD-2LS (cheaper than full rank) was not tested.
- The heavy-tailed stress test (Student-t, ν = 3, unnormalized) produces norm outliers that dominate the softmax. It is an extreme case, not a model of normalized production embeddings.

## Reproduce

```bash
pip install numpy scipy faiss-cpu matplotlib
cd src
python test_twols.py                                   # brute-force correctness check
for k in balanced unbalanced; do for s in 42 43 44; do
  python run_repro.py $k $s && python run_hybrid.py ${k}_gaussian_s$s; done; done
python analyze.py gaussian && python plot.py gaussian  # tables + figure
python diagnose.py balanced_gaussian_s42               # merged-cluster attribution
OMP_NUM_THREADS=1 python bench.py balanced_gaussian_s42 300
```
About 30 minutes on a 4-core CPU with 16 GB RAM; no GPU. Raw per-query results are in `results/`.
