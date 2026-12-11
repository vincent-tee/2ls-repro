# Pre-registered hypothesis (written before any modification code was run)

Date: 2026-12-09. At this point only the baseline reproduction (2LS / S-2LS / SD-2LS) was running;
no hybrid estimator had been implemented or evaluated.

## Weakness targeted

SD-2LS corrects the cluster weights with a second-order cumulant term
`q^T Σ_c q / (2τ²)`. Two concerns:

1. **Cost and memory.** Computed exactly (as in the paper's latency table, which uses full-rank
   Σ_c), the term costs `C·d²` FLOPs per query and `C·d²` floats of storage. For C=1024, d=100 that
   is ~10M FLOPs/query and 82 MB. At d=768 it is ~600M FLOPs/query and 4.8 GB, which rules it out for
   production embedding sizes.
2. **Accuracy at low temperature.** A second-order expansion of `log Z_c` is exact only if `q·x` is
   Gaussian within a cluster. Higher cumulants enter with weight `1/τ^k`, so the error should grow as τ
   falls and on heavy-tailed clusters, and it lands on the high-mass clusters that dominate the KL.

## Modification: exact head + cheap tail ("H-2LS")

For each query: score clusters with the cheap S-2LS weight `log n_c + q·μ_c/τ`, take the top-m
clusters, replace their weights with the **exact** `log Z_c` (scan their items), keep the estimate for
the rest, then sample as usual. Within-cluster sampling is unchanged.
`H-S-2LS(m)` uses an S-2LS tail; `H-SD-2LS(m)` uses an SD-2LS tail (ablation).

Matched-compute accounting (cluster-selection stage, FLOPs per query):
- S-2LS: `C·d`
- SD-2LS: `C·d + C·d²`
- H-S-2LS(m): `C·d + d·Σ_{c∈head} n_c` (≈ `C·d + m·(N/C)·d`)

SD-2LS's budget therefore buys `m* ≈ C²d/N ≈ 105` exact clusters for N=1M, d=100, C=1024.

Compute-matched baseline for the hybrid: **truncated IVF softmax** over the same top-m clusters
(exact within the head, zero mass outside).

## Predictions (on synthetic balanced + unbalanced, 3 seeds, 1000 queries, τ ∈ {0.05, 0.1, 0.2})

- **P1 (main).** At matched FLOPs (H-S-2LS with m chosen so its FLOPs ≤ SD-2LS's), H-S-2LS has lower
  mean KL than SD-2LS at every τ, on both datasets, in all 3 seeds. It also needs no covariance storage.
- **P2.** At equal m, H-S-2LS has lower KL than truncated IVF softmax for every m tested
  (m ∈ {1, 2, 4, 8, 16, 32, 64}).
- **P3 (ablation).** The gain from SD's dispersion term over S, measured as KL(H-S-2LS) / KL(H-SD-2LS),
  shrinks toward 1 as m grows: the exact head absorbs what the dispersion term corrects.
- **P4 (stress test).** On heavy-tailed clusters (Student-t, ν=3, same variance), SD-2LS's advantage
  over S-2LS shrinks, and the hybrid's relative gain over SD-2LS grows compared with Gaussian clusters.

## What counts as failure

- P1 fails if, at matched FLOPs, H-S-2LS's mean KL is not below SD-2LS's in at least 5 of the 6
  (dataset × τ) cells, or the seed-to-seed ranges overlap in more than 1 cell.
- The idea is "not worth it" if H-S-2LS needs m > 105 (i.e. more than SD-2LS's FLOP budget) to match
  SD-2LS at τ = 0.1.
- Either outcome is reported as is.

## Known caveats decided in advance

- FLOPs are a proxy. I will also time both paths with NumPy on this machine (4 CPU cores).
- A low-rank Σ_c approximation would make SD-2LS cheaper. The paper's own table uses full rank, so that
  is the comparison here; low-rank is noted as a limitation, not tested.
- Synthetic Gaussian clusters favour SD-2LS by construction (its assumption holds exactly within a GMM
  component), so the Gaussian results are a conservative test of the hybrid.
