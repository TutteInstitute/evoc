# Layout options and EVoC clustering quality

Does UMAP 0.6's layout machinery (Adam, the tanh soft gradient cap that makes
high repulsion usable, hard-negative mining, the radial lookup table) improve
EVoC's clustering, or does it blur the density contrast HDBSCAN relies on?

## Findings

**Short answer: higher repulsion and hard negatives do not help EVoC's
clustering; the tanh cap at the default strength sometimes does, but not
robustly enough to change defaults on this evidence.**

1. **Higher repulsion strength hurts clustering.** With every optimizer and
   cap, ARI and seed-to-seed agreement fall as `repulsion_strength` goes past
   1-2 (MNIST momentum/clip: 0.898 at 1, 0.650 at 8, 0.542 at 16; Adam/tanh:
   0.922 at 2, 0.837 at 16). k-NN preservation rises, so the layout keeps more
   local structure while losing the cluster-level density contrast: layers get
   more clusters than classes and more noise.
2. **The tanh cap beats clipping at the same strength.** It is gentler than the
   per-coordinate ±4 clip near the source (a per-sample step of at most
   min(gamma, 16) ≈ 1 instead of up to 4·sqrt(dim)), so clusters come out
   denser (silhouette 0.49 → 0.62 on MNIST) and more stable between seeds,
   at the price of k-NN preservation (0.23 → 0.18).
3. **Best configs at EVoC's default 4 dimensions:**
   - `optimizer="momentum", gradient_cap="tanh"` (strength 1): MNIST ARI
     0.929 vs 0.898 (seed ARI 0.977 vs 0.943); Fashion ARI 0.363 vs 0.356 (seed
     ARI 0.832 vs 0.546). Layout time +10-20% at 12 threads (about +50%
     single-threaded).
   - `optimizer="adam", gradient_cap="tanh", repulsion_strength=2,
     adam_alpha=2`: MNIST 0.931 (seed ARI 0.974) at about half the default's
     layout time, but Fashion 0.338 (below the default).
4. **Neither holds up at 12 dimensions** (`--node-embedding-dim 12`): on MNIST
   both over-split (11-13 clusters) and fall below the default (0.869 and
   0.821 vs 0.895), while on Fashion both beat it (0.337, 0.353 vs 0.296).
   The tanh cap's denser clusters seem to fragment classes when there are
   more dimensions to separate in.
5. **Hard-negative mining hurts clustering everywhere** (range n/16 or n/4,
   with or without excluding graph neighbours, momentum or Adam, strengths
   1-8): MNIST ARI 0.70-0.89 vs 0.898-0.929 without it, coverage down to
   0.83-0.92, seed ARI down to 0.42-0.93. It raises k-NN preservation (to
   0.26-0.28), i.e. it improves local neighbourhoods and blurs cluster density,
   the effect we were worried about. n/16 is worse than n/4; excluding graph
   neighbours makes little difference. It also costs 30-100% more layout time
   (a projection and sort every epoch).
6. **More epochs (100) does not help** the 4-D winners on MNIST (they
   over-separate: momentum/tanh 0.862, Adam/tanh rep2 0.783 ± 0.149), although
   on Fashion some 100-epoch Adam configs give the best ARIs seen (0.389-0.401).
7. **Adam needs a larger step than UMAP's schedule** for EVoC's 50 epochs:
   `adam_alpha=2` beats 1 and 0.5. Rescaling the label-propagation init to the
   budget-aware radius (`init_rescale="isotropic"`) at factor 1 is about as
   good as not rescaling (MNIST 0.925 vs 0.912); factor 2 is worse.
8. **Lookup table:** it speeds up tanh-capped layouts by 15-30% single-threaded
   (Adam/tanh on MNIST: 1.12 s → 0.88 s at 50 epochs, 5.6 s → 3.8 s at 200)
   and is usually faster but within noise at 12 threads, where a layout takes
   0.15-0.6 s. Results stay within 1e-5 relative of direct evaluation.

**Recommendation:** keep the defaults. If one option is promoted later, it
should be `gradient_cap="tanh"` with the momentum optimizer (no extra cost,
better seed stability on both datasets in 4-D). It first needs checking on real
embedding datasets and at the 5-15 dimensions that larger `n_neighbors` give,
because of the 12-D over-splitting on MNIST. Adam is worth keeping as an
option for speed (about 2x faster layouts at 12 threads) but is not better
for clustering.
Hard negatives and high repulsion strengths are not useful for EVoC.

## Setup

- Code: this branch (stacked on `p0-correctness-fixes`), git `8a217e6` for
  the grids; Apple M2, 12 numba threads, Python 3.12.
- Data: MNIST and Fashion-MNIST, 70,000 float rows each, shuffled. No labelled
  embedding sets were available locally, and downloading models / datasets
  beyond MNIST/Fashion needs approval, so they are not included.
- Pipeline: `evoc_clusters` defaults (`n_neighbors=15`, so 4-D embedding,
  50 epochs, label-propagation init, momentum alpha 0.1); the k-NN graph and
  init are shared per seed and each config reruns only `node_embedding` and
  `cluster_embedding` (`benchmarks/layout_quality_eval.py`). Seeds 0-2.
- Metrics: ARI / AMI of the layer whose cluster count is closest to the
  number of classes (noise as its own class), clustered-only ARI with
  coverage, best-layer ARI, layers, ARI between seeds, k-NN preservation
  (k = 15), silhouette on non-noise points (10k sample), layout time.
- Reproduce: `python benchmarks/layout_quality_eval.py --datasets mnist fashion
  --seeds 3 --stage a b` (likewise `c`, `d epochs`), `--node-embedding-dim 12`
  for the 12-D check, `python benchmarks/layout_timing.py --epochs 50 200`, and
  `python benchmarks/summarize_layout_eval.py benchmarks/results/layout_eval_json/*.json`
  for these tables. Raw results are in `layout_eval_json/`.

Columns below: ARI / AMI / clustered ARI @ coverage are for the layer closest
to the class count; values are mean ± std over the 3 seeds; "clusters@closest"
lists that layer's cluster count per seed.

## (a) Gradient cap × repulsion strength (momentum), and (b) Adam × strength

`momentum-clip-rep1` is the default (identical results).

**fashion**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.356 ± 0.026 | 0.566 ± 0.024 | 0.531 @ 0.78 | 0.356 ± 0.026 | 6.7 | 11/10/7 | 0.546 ± 0.087 | 0.199 | 0.399 | 0.36 |
| momentum-clip-rep0.5 | 0.337 ± 0.032 | 0.558 ± 0.025 | 0.537 @ 0.75 | 0.338 ± 0.032 | 7.0 | 11/8/7 | 0.494 ± 0.046 | 0.197 | 0.435 | 0.36 |
| momentum-clip-rep1 | 0.356 ± 0.026 | 0.566 ± 0.024 | 0.531 @ 0.78 | 0.356 ± 0.026 | 6.7 | 11/10/7 | 0.546 ± 0.087 | 0.199 | 0.399 | 0.34 |
| momentum-clip-rep2 | 0.284 ± 0.093 | 0.544 ± 0.044 | 0.536 @ 0.72 | 0.345 ± 0.051 | 6.3 | 9/12/15 | 0.448 ± 0.066 | 0.199 | 0.398 | 0.37 |
| momentum-clip-rep4 | 0.284 ± 0.059 | 0.542 ± 0.018 | 0.519 @ 0.75 | 0.320 ± 0.036 | 6.3 | 22/13/13 | 0.500 ± 0.039 | 0.199 | 0.398 | 0.45 |
| momentum-clip-rep8 | 0.322 ± 0.023 | 0.541 ± 0.011 | 0.514 @ 0.79 | 0.322 ± 0.023 | 5.7 | 11/14/12 | 0.524 ± 0.033 | 0.199 | 0.378 | 0.36 |
| momentum-clip-rep16 | 0.391 ± 0.020 | 0.577 ± 0.006 | 0.512 @ 0.81 | 0.391 ± 0.020 | 6.3 | 6/14/11 | 0.523 ± 0.086 | 0.198 | 0.335 | 0.36 |
| momentum-tanh-rep0.5 | 0.334 ± 0.021 | 0.573 ± 0.007 | 0.571 @ 0.72 | 0.334 ± 0.021 | 6.0 | 10/7/10 | 0.560 ± 0.116 | 0.143 | 0.614 | 0.40 |
| momentum-tanh-rep1 | 0.363 ± 0.003 | 0.571 ± 0.005 | 0.433 @ 0.84 | 0.363 ± 0.003 | 7.0 | 7/7/7 | 0.832 ± 0.040 | 0.155 | 0.493 | 0.40 |
| momentum-tanh-rep2 | 0.339 ± 0.033 | 0.561 ± 0.014 | 0.579 @ 0.74 | 0.339 ± 0.033 | 5.7 | 10/10/13 | 0.632 ± 0.021 | 0.172 | 0.500 | 0.52 |
| momentum-tanh-rep4 | 0.370 ± 0.023 | 0.562 ± 0.009 | 0.535 @ 0.80 | 0.370 ± 0.023 | 6.3 | 11/9/10 | 0.628 ± 0.055 | 0.190 | 0.413 | 0.43 |
| momentum-tanh-rep8 | 0.340 ± 0.029 | 0.551 ± 0.017 | 0.515 @ 0.79 | 0.340 ± 0.029 | 6.3 | 10/9/12 | 0.523 ± 0.007 | 0.206 | 0.342 | 0.39 |
| momentum-tanh-rep16 | 0.272 ± 0.053 | 0.530 ± 0.013 | 0.505 @ 0.75 | 0.315 ± 0.013 | 6.0 | 12/17/12 | 0.454 ± 0.049 | 0.228 | 0.353 | 0.39 |
| adam-tanh-rep0.5 | 0.310 ± 0.007 | 0.557 ± 0.004 | 0.638 @ 0.68 | 0.310 ± 0.007 | 5.7 | 10/11/10 | 0.619 ± 0.036 | 0.135 | 0.608 | 0.20 |
| adam-tanh-rep1 | 0.322 ± 0.025 | 0.559 ± 0.008 | 0.617 @ 0.70 | 0.322 ± 0.025 | 5.7 | 10/11/11 | 0.603 ± 0.035 | 0.147 | 0.599 | 0.20 |
| adam-tanh-rep2 | 0.290 ± 0.054 | 0.526 ± 0.016 | 0.535 @ 0.72 | 0.341 ± 0.019 | 6.7 | 9/14/8 | 0.531 ± 0.084 | 0.160 | 0.494 | 0.25 |
| adam-tanh-rep4 | 0.265 ± 0.036 | 0.525 ± 0.018 | 0.543 @ 0.72 | 0.265 ± 0.036 | 5.7 | 13/16/12 | 0.491 ± 0.016 | 0.171 | 0.421 | 0.19 |
| adam-tanh-rep8 | 0.290 ± 0.076 | 0.538 ± 0.028 | 0.489 @ 0.74 | 0.290 ± 0.076 | 6.3 | 22/6/10 | 0.438 ± 0.133 | 0.175 | 0.365 | 0.19 |
| adam-tanh-rep16 | 0.240 ± 0.096 | 0.519 ± 0.056 | 0.500 @ 0.67 | 0.250 ± 0.083 | 6.7 | 22/9/8 | 0.341 ± 0.053 | 0.174 | 0.404 | 0.19 |
| adam-clip-rep0.5 | 0.265 ± 0.040 | 0.511 ± 0.024 | 0.541 @ 0.70 | 0.265 ± 0.040 | 6.7 | 10/10/12 | 0.475 ± 0.034 | 0.180 | 0.385 | 0.16 |
| adam-clip-rep1 | 0.262 ± 0.068 | 0.519 ± 0.028 | 0.514 @ 0.72 | 0.276 ± 0.068 | 6.3 | 13/17/10 | 0.447 ± 0.066 | 0.183 | 0.400 | 0.16 |
| adam-clip-rep2 | 0.288 ± 0.044 | 0.521 ± 0.033 | 0.539 @ 0.71 | 0.288 ± 0.044 | 6.0 | 7/11/11 | 0.453 ± 0.068 | 0.180 | 0.373 | 0.18 |
| adam-clip-rep4 | 0.254 ± 0.055 | 0.520 ± 0.022 | 0.527 @ 0.70 | 0.254 ± 0.055 | 6.3 | 8/25/11 | 0.428 ± 0.060 | 0.173 | 0.385 | 0.18 |
| adam-clip-rep8 | 0.236 ± 0.051 | 0.505 ± 0.011 | 0.488 @ 0.69 | 0.291 ± 0.048 | 6.3 | 5/15/16 | 0.432 ± 0.135 | 0.165 | 0.405 | 0.18 |
| adam-clip-rep16 | 0.275 ± 0.060 | 0.534 ± 0.024 | 0.553 @ 0.70 | 0.275 ± 0.060 | 5.7 | 11/16/10 | 0.413 ± 0.014 | 0.156 | 0.492 | 0.16 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.898 ± 0.004 | 0.895 ± 0.002 | 0.963 @ 0.95 | 0.898 ± 0.004 | 7.0 | 10/10/10 | 0.943 ± 0.007 | 0.234 | 0.494 | 0.34 |
| momentum-clip-rep0.5 | 0.878 ± 0.013 | 0.885 ± 0.006 | 0.967 @ 0.93 | 0.878 ± 0.013 | 6.7 | 10/10/10 | 0.918 ± 0.012 | 0.235 | 0.509 | 0.42 |
| momentum-clip-rep1 | 0.898 ± 0.004 | 0.895 ± 0.002 | 0.963 @ 0.95 | 0.898 ± 0.004 | 7.0 | 10/10/10 | 0.943 ± 0.007 | 0.234 | 0.494 | 0.35 |
| momentum-clip-rep2 | 0.905 ± 0.019 | 0.900 ± 0.010 | 0.956 @ 0.96 | 0.905 ± 0.019 | 6.7 | 10/11/10 | 0.934 ± 0.019 | 0.232 | 0.477 | 0.35 |
| momentum-clip-rep4 | 0.850 ± 0.030 | 0.874 ± 0.014 | 0.934 @ 0.93 | 0.850 ± 0.030 | 7.0 | 12/11/12 | 0.900 ± 0.016 | 0.230 | 0.466 | 0.41 |
| momentum-clip-rep8 | 0.650 ± 0.078 | 0.788 ± 0.029 | 0.891 @ 0.83 | 0.650 ± 0.078 | 6.3 | 13/15/15 | 0.526 ± 0.033 | 0.228 | 0.437 | 0.36 |
| momentum-clip-rep16 | 0.542 ± 0.034 | 0.745 ± 0.018 | 0.731 @ 0.83 | 0.542 ± 0.034 | 7.0 | 15/4/16 | 0.487 ± 0.165 | 0.227 | 0.415 | 0.35 |
| momentum-tanh-rep0.5 | 0.904 ± 0.005 | 0.899 ± 0.003 | 0.964 @ 0.95 | 0.904 ± 0.005 | 5.7 | 10/10/10 | 0.962 ± 0.002 | 0.176 | 0.657 | 0.51 |
| momentum-tanh-rep1 | 0.929 ± 0.001 | 0.914 ± 0.001 | 0.959 @ 0.97 | 0.929 ± 0.001 | 7.3 | 10/10/10 | 0.977 ± 0.002 | 0.183 | 0.625 | 0.40 |
| momentum-tanh-rep2 | 0.875 ± 0.048 | 0.888 ± 0.024 | 0.941 @ 0.94 | 0.875 ± 0.048 | 7.0 | 11/10/12 | 0.888 ± 0.026 | 0.195 | 0.579 | 0.43 |
| momentum-tanh-rep4 | 0.809 ± 0.089 | 0.859 ± 0.042 | 0.930 @ 0.90 | 0.809 ± 0.089 | 7.0 | 13/13/10 | 0.740 ± 0.056 | 0.215 | 0.504 | 0.53 |
| momentum-tanh-rep8 | 0.837 ± 0.023 | 0.867 ± 0.010 | 0.937 @ 0.91 | 0.837 ± 0.023 | 7.0 | 11/12/12 | 0.833 ± 0.053 | 0.239 | 0.453 | 0.38 |
| momentum-tanh-rep16 | 0.817 ± 0.070 | 0.856 ± 0.031 | 0.942 @ 0.90 | 0.817 ± 0.070 | 7.0 | 13/11/11 | 0.753 ± 0.070 | 0.267 | 0.388 | 0.47 |
| adam-tanh-rep0.5 | 0.886 ± 0.002 | 0.889 ± 0.001 | 0.966 @ 0.94 | 0.886 ± 0.002 | 6.7 | 10/10/10 | 0.942 ± 0.003 | 0.168 | 0.646 | 0.18 |
| adam-tanh-rep1 | 0.912 ± 0.003 | 0.903 ± 0.002 | 0.963 @ 0.96 | 0.912 ± 0.003 | 6.7 | 10/10/10 | 0.960 ± 0.003 | 0.181 | 0.613 | 0.20 |
| adam-tanh-rep2 | 0.922 ± 0.002 | 0.909 ± 0.001 | 0.960 @ 0.97 | 0.922 ± 0.002 | 7.3 | 10/10/10 | 0.964 ± 0.003 | 0.193 | 0.565 | 0.24 |
| adam-tanh-rep4 | 0.902 ± 0.023 | 0.898 ± 0.011 | 0.955 @ 0.95 | 0.902 ± 0.023 | 7.7 | 10/10/11 | 0.920 ± 0.023 | 0.204 | 0.517 | 0.22 |
| adam-tanh-rep8 | 0.904 ± 0.005 | 0.897 ± 0.004 | 0.965 @ 0.95 | 0.904 ± 0.005 | 7.0 | 10/10/10 | 0.939 ± 0.002 | 0.202 | 0.467 | 0.18 |
| adam-tanh-rep16 | 0.837 ± 0.029 | 0.863 ± 0.015 | 0.968 @ 0.91 | 0.837 ± 0.029 | 6.7 | 11/10/10 | 0.817 ± 0.031 | 0.186 | 0.447 | 0.20 |
| adam-clip-rep0.5 | 0.828 ± 0.026 | 0.862 ± 0.010 | 0.968 @ 0.89 | 0.828 ± 0.026 | 6.7 | 10/10/10 | 0.837 ± 0.025 | 0.219 | 0.467 | 0.15 |
| adam-clip-rep1 | 0.866 ± 0.010 | 0.877 ± 0.004 | 0.966 @ 0.92 | 0.866 ± 0.010 | 6.7 | 10/10/10 | 0.892 ± 0.003 | 0.222 | 0.441 | 0.15 |
| adam-clip-rep2 | 0.893 ± 0.006 | 0.891 ± 0.004 | 0.966 @ 0.94 | 0.893 ± 0.006 | 6.7 | 10/10/10 | 0.929 ± 0.005 | 0.215 | 0.429 | 0.17 |
| adam-clip-rep4 | 0.892 ± 0.021 | 0.891 ± 0.012 | 0.963 @ 0.94 | 0.892 ± 0.021 | 7.0 | 10/10/10 | 0.922 ± 0.017 | 0.202 | 0.440 | 0.17 |
| adam-clip-rep8 | 0.872 ± 0.031 | 0.883 ± 0.014 | 0.953 @ 0.93 | 0.872 ± 0.031 | 7.0 | 11/10/12 | 0.885 ± 0.019 | 0.185 | 0.476 | 0.15 |
| adam-clip-rep16 | 0.836 ± 0.048 | 0.867 ± 0.021 | 0.941 @ 0.91 | 0.836 ± 0.048 | 6.3 | 11/11/13 | 0.826 ± 0.025 | 0.167 | 0.527 | 0.17 |

## (c) Hard negatives

`hn16` / `hn4`: `negative_selection_range` n/16 / n/4; `-excl`:
`exclude_graph_neighbors=True`. Repulsion from hard negatives is scaled by
(range/n)^0.75, adapted every 10 epochs for Adam (UMAP 0.6's rule).

**fashion**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.356 ± 0.026 | 0.566 ± 0.024 | 0.531 @ 0.78 | 0.356 ± 0.026 | 6.7 | 11/10/7 | 0.546 ± 0.087 | 0.199 | 0.399 | 0.37 |
| adam-tanh-rep1-hn16 | 0.084 ± 0.015 | 0.419 ± 0.014 | 0.436 @ 0.53 | 0.266 ± 0.085 | 7.0 | 18/18/19 | 0.379 ± 0.016 | 0.228 | 0.354 | 0.35 |
| adam-tanh-rep1-hn16-excl | 0.199 ± 0.066 | 0.483 ± 0.049 | 0.581 @ 0.57 | 0.260 ± 0.082 | 7.3 | 9/9/7 | 0.322 ± 0.073 | 0.229 | 0.369 | 0.38 |
| adam-tanh-rep1-hn4 | 0.279 ± 0.077 | 0.541 ± 0.037 | 0.508 @ 0.70 | 0.291 ± 0.086 | 6.7 | 16/8/10 | 0.404 ± 0.063 | 0.197 | 0.377 | 0.35 |
| adam-tanh-rep1-hn4-excl | 0.240 ± 0.013 | 0.510 ± 0.004 | 0.595 @ 0.67 | 0.306 ± 0.058 | 7.0 | 12/10/13 | 0.518 ± 0.018 | 0.198 | 0.410 | 0.39 |
| adam-tanh-rep2-hn16 | 0.172 ± 0.088 | 0.445 ± 0.062 | 0.584 @ 0.53 | 0.260 ± 0.082 | 6.7 | 7/10/7 | 0.259 ± 0.040 | 0.240 | 0.327 | 0.35 |
| adam-tanh-rep2-hn16-excl | 0.109 ± 0.031 | 0.427 ± 0.013 | 0.527 @ 0.52 | 0.246 ± 0.074 | 6.3 | 20/8/17 | 0.350 ± 0.050 | 0.241 | 0.330 | 0.39 |
| adam-tanh-rep2-hn4 | 0.273 ± 0.095 | 0.542 ± 0.049 | 0.567 @ 0.67 | 0.273 ± 0.095 | 6.7 | 13/11/6 | 0.374 ± 0.092 | 0.214 | 0.335 | 0.36 |
| adam-tanh-rep2-hn4-excl | 0.252 ± 0.073 | 0.522 ± 0.038 | 0.522 @ 0.68 | 0.280 ± 0.048 | 7.3 | 11/14/7 | 0.421 ± 0.066 | 0.215 | 0.332 | 0.39 |
| adam-tanh-rep8-hn16 | 0.205 ± 0.108 | 0.470 ± 0.062 | 0.420 @ 0.60 | 0.256 ± 0.046 | 6.0 | 21/5/6 | 0.395 ± 0.084 | 0.246 | 0.205 | 0.33 |
| adam-tanh-rep8-hn16-excl | 0.196 ± 0.085 | 0.466 ± 0.050 | 0.535 @ 0.61 | 0.225 ± 0.064 | 6.3 | 14/11/7 | 0.268 ± 0.042 | 0.251 | 0.198 | 0.38 |
| adam-tanh-rep8-hn4 | 0.252 ± 0.085 | 0.512 ± 0.044 | 0.517 @ 0.70 | 0.300 ± 0.065 | 6.7 | 13/5/12 | 0.360 ± 0.100 | 0.230 | 0.241 | 0.33 |
| adam-tanh-rep8-hn4-excl | 0.187 ± 0.095 | 0.479 ± 0.046 | 0.519 @ 0.61 | 0.264 ± 0.087 | 6.3 | 7/10/17 | 0.334 ± 0.105 | 0.231 | 0.253 | 0.38 |
| momentum-tanh-rep1-hn16 | 0.243 ± 0.103 | 0.516 ± 0.055 | 0.457 @ 0.65 | 0.260 ± 0.079 | 6.7 | 8/18/5 | 0.488 ± 0.177 | 0.244 | 0.354 | 0.54 |
| momentum-tanh-rep1-hn16-excl | 0.216 ± 0.082 | 0.493 ± 0.046 | 0.503 @ 0.63 | 0.282 ± 0.080 | 7.0 | 12/16/5 | 0.432 ± 0.130 | 0.245 | 0.368 | 0.60 |
| momentum-tanh-rep1-hn4 | 0.277 ± 0.090 | 0.537 ± 0.040 | 0.501 @ 0.71 | 0.337 ± 0.019 | 6.7 | 20/10/7 | 0.538 ± 0.084 | 0.210 | 0.401 | 0.54 |
| momentum-tanh-rep1-hn4-excl | 0.263 ± 0.092 | 0.536 ± 0.043 | 0.512 @ 0.68 | 0.341 ± 0.029 | 6.7 | 19/9/7 | 0.583 ± 0.093 | 0.209 | 0.414 | 0.60 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.898 ± 0.004 | 0.895 ± 0.002 | 0.963 @ 0.95 | 0.898 ± 0.004 | 7.0 | 10/10/10 | 0.943 ± 0.007 | 0.234 | 0.494 | 0.39 |
| adam-tanh-rep1-hn16 | 0.704 ± 0.039 | 0.811 ± 0.012 | 0.971 @ 0.83 | 0.704 ± 0.039 | 6.0 | 10/10/10 | 0.694 ± 0.025 | 0.260 | 0.394 | 0.34 |
| adam-tanh-rep1-hn16-excl | 0.750 ± 0.038 | 0.823 ± 0.017 | 0.943 @ 0.87 | 0.750 ± 0.038 | 6.3 | 10/10/9 | 0.740 ± 0.026 | 0.260 | 0.387 | 0.37 |
| adam-tanh-rep1-hn4 | 0.838 ± 0.015 | 0.865 ± 0.006 | 0.970 @ 0.90 | 0.838 ± 0.015 | 6.7 | 10/10/10 | 0.871 ± 0.009 | 0.234 | 0.423 | 0.33 |
| adam-tanh-rep1-hn4-excl | 0.865 ± 0.013 | 0.877 ± 0.007 | 0.968 @ 0.92 | 0.865 ± 0.013 | 7.0 | 10/10/10 | 0.903 ± 0.006 | 0.234 | 0.422 | 0.36 |
| adam-tanh-rep2-hn16 | 0.718 ± 0.029 | 0.811 ± 0.009 | 0.946 @ 0.85 | 0.718 ± 0.029 | 7.3 | 10/10/9 | 0.685 ± 0.023 | 0.269 | 0.348 | 0.33 |
| adam-tanh-rep2-hn16-excl | 0.678 ± 0.062 | 0.797 ± 0.024 | 0.864 @ 0.86 | 0.678 ± 0.062 | 6.3 | 10/10/7 | 0.590 ± 0.078 | 0.271 | 0.342 | 0.35 |
| adam-tanh-rep2-hn4 | 0.844 ± 0.027 | 0.867 ± 0.010 | 0.966 @ 0.91 | 0.844 ± 0.027 | 7.3 | 10/10/10 | 0.854 ± 0.024 | 0.252 | 0.370 | 0.32 |
| adam-tanh-rep2-hn4-excl | 0.847 ± 0.018 | 0.867 ± 0.008 | 0.966 @ 0.91 | 0.847 ± 0.018 | 7.0 | 10/10/10 | 0.869 ± 0.007 | 0.252 | 0.373 | 0.35 |
| adam-tanh-rep8-hn16 | 0.549 ± 0.041 | 0.741 ± 0.020 | 0.879 @ 0.78 | 0.549 ± 0.041 | 6.7 | 10/10/8 | 0.420 ± 0.025 | 0.278 | 0.247 | 0.30 |
| adam-tanh-rep8-hn16-excl | 0.558 ± 0.024 | 0.739 ± 0.016 | 0.911 @ 0.78 | 0.558 ± 0.024 | 6.3 | 10/9/9 | 0.469 ± 0.006 | 0.282 | 0.253 | 0.34 |
| adam-tanh-rep8-hn4 | 0.729 ± 0.036 | 0.811 ± 0.013 | 0.957 @ 0.86 | 0.729 ± 0.036 | 6.0 | 10/11/10 | 0.668 ± 0.030 | 0.263 | 0.277 | 0.30 |
| adam-tanh-rep8-hn4-excl | 0.653 ± 0.050 | 0.777 ± 0.021 | 0.844 @ 0.86 | 0.653 ± 0.050 | 6.7 | 10/7/9 | 0.554 ± 0.057 | 0.264 | 0.236 | 0.35 |
| momentum-tanh-rep1-hn16 | 0.800 ± 0.008 | 0.847 ± 0.002 | 0.972 @ 0.88 | 0.800 ± 0.008 | 6.0 | 10/10/10 | 0.831 ± 0.005 | 0.283 | 0.407 | 0.56 |
| momentum-tanh-rep1-hn16-excl | 0.797 ± 0.024 | 0.846 ± 0.009 | 0.972 @ 0.88 | 0.797 ± 0.024 | 6.3 | 10/10/10 | 0.820 ± 0.006 | 0.283 | 0.404 | 0.60 |
| momentum-tanh-rep1-hn4 | 0.883 ± 0.012 | 0.886 ± 0.006 | 0.967 @ 0.93 | 0.883 ± 0.012 | 6.7 | 10/10/10 | 0.925 ± 0.013 | 0.246 | 0.449 | 0.55 |
| momentum-tanh-rep1-hn4-excl | 0.887 ± 0.014 | 0.888 ± 0.007 | 0.967 @ 0.94 | 0.887 ± 0.014 | 6.3 | 10/10/10 | 0.929 ± 0.009 | 0.246 | 0.446 | 0.62 |

## (d) Retune of the winners, and 100 epochs

Momentum: `initial_alpha` 0.05 / 0.2 (default 0.1) and strength 0.75 / 1.5.
Adam: `adam_alpha` 0.5 / 2 and `init_rescale="isotropic"` with
`init_scale_factor` 0.5 / 1 / 2. `-e100`: `n_epochs=100`.

**fashion**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.356 ± 0.026 | 0.566 ± 0.024 | 0.531 @ 0.78 | 0.356 ± 0.026 | 6.7 | 11/10/7 | 0.546 ± 0.087 | 0.199 | 0.399 | 0.36 |
| momentum-tanh-rep1-alpha0.05 | 0.325 ± 0.012 | 0.557 ± 0.004 | 0.620 @ 0.70 | 0.336 ± 0.005 | 6.0 | 10/11/10 | 0.660 ± 0.025 | 0.154 | 0.600 | 0.41 |
| momentum-tanh-rep1-alpha0.2 | 0.377 ± 0.019 | 0.577 ± 0.014 | 0.469 @ 0.85 | 0.377 ± 0.019 | 6.7 | 7/6/11 | 0.645 ± 0.169 | 0.151 | 0.499 | 0.40 |
| momentum-tanh-rep0.75 | 0.348 ± 0.018 | 0.575 ± 0.005 | 0.567 @ 0.75 | 0.348 ± 0.018 | 6.0 | 10/10/7 | 0.577 ± 0.069 | 0.150 | 0.568 | 0.40 |
| momentum-tanh-rep1.5 | 0.307 ± 0.075 | 0.550 ± 0.030 | 0.562 @ 0.73 | 0.307 ± 0.075 | 6.0 | 11/10/18 | 0.561 ± 0.078 | 0.164 | 0.529 | 0.40 |
| adam-tanh-rep1-adam_alpha0.5 | 0.230 ± 0.061 | 0.519 ± 0.027 | 0.582 @ 0.64 | 0.343 ± 0.021 | 6.3 | 19/17/10 | 0.496 ± 0.075 | 0.153 | 0.562 | 0.21 |
| adam-tanh-rep1-adam_alpha2 | 0.339 ± 0.010 | 0.560 ± 0.003 | 0.494 @ 0.77 | 0.339 ± 0.010 | 6.0 | 7/10/7 | 0.561 ± 0.162 | 0.138 | 0.518 | 0.21 |
| adam-tanh-rep2-adam_alpha0.5 | 0.344 ± 0.041 | 0.573 ± 0.032 | 0.537 @ 0.72 | 0.344 ± 0.041 | 6.7 | 6/7/9 | 0.511 ± 0.150 | 0.160 | 0.497 | 0.21 |
| adam-tanh-rep2-adam_alpha2 | 0.338 ± 0.025 | 0.553 ± 0.012 | 0.570 @ 0.75 | 0.338 ± 0.025 | 6.3 | 11/9/15 | 0.560 ± 0.061 | 0.153 | 0.495 | 0.20 |
| adam-tanh-rep1-init0.5 | 0.326 ± 0.026 | 0.559 ± 0.007 | 0.613 @ 0.70 | 0.326 ± 0.026 | 5.3 | 10/11/11 | 0.593 ± 0.032 | 0.147 | 0.599 | 0.21 |
| adam-tanh-rep1-init1 | 0.347 ± 0.011 | 0.563 ± 0.003 | 0.600 @ 0.73 | 0.350 ± 0.008 | 6.0 | 10/10/9 | 0.629 ± 0.005 | 0.141 | 0.569 | 0.20 |
| adam-tanh-rep1-init2 | 0.306 ± 0.008 | 0.547 ± 0.007 | 0.468 @ 0.80 | 0.306 ± 0.008 | 5.7 | 17/16/19 | 0.683 ± 0.019 | 0.138 | 0.576 | 0.19 |
| adam-tanh-rep2-init0.5 | 0.352 ± 0.031 | 0.564 ± 0.025 | 0.534 @ 0.77 | 0.352 ± 0.031 | 7.0 | 8/7/10 | 0.499 ± 0.074 | 0.159 | 0.500 | 0.21 |
| adam-tanh-rep2-init1 | 0.354 ± 0.007 | 0.558 ± 0.008 | 0.561 @ 0.76 | 0.354 ± 0.007 | 6.3 | 11/8/11 | 0.560 ± 0.052 | 0.152 | 0.497 | 0.20 |
| adam-tanh-rep2-init2 | 0.377 ± 0.081 | 0.574 ± 0.034 | 0.511 @ 0.83 | 0.377 ± 0.081 | 6.0 | 12/15/11 | 0.595 ± 0.136 | 0.146 | 0.595 | 0.18 |
| default-e100 | 0.314 ± 0.018 | 0.530 ± 0.006 | 0.553 @ 0.74 | 0.314 ± 0.018 | 5.7 | 10/11/10 | 0.614 ± 0.033 | 0.206 | 0.445 | 0.71 |
| momentum-clip-rep2-e100 | 0.366 ± 0.005 | 0.562 ± 0.007 | 0.496 @ 0.80 | 0.366 ± 0.005 | 6.0 | 6/10/11 | 0.536 ± 0.097 | 0.206 | 0.382 | 0.71 |
| momentum-tanh-rep1-e100 | 0.373 ± 0.019 | 0.582 ± 0.008 | 0.515 @ 0.83 | 0.373 ± 0.019 | 6.3 | 7/11/12 | 0.606 ± 0.112 | 0.156 | 0.515 | 0.82 |
| adam-tanh-rep1-e100 | 0.297 ± 0.046 | 0.544 ± 0.022 | 0.542 @ 0.73 | 0.297 ± 0.046 | 5.7 | 11/12/18 | 0.589 ± 0.042 | 0.153 | 0.546 | 0.40 |
| adam-tanh-rep2-e100 | 0.389 ± 0.013 | 0.575 ± 0.009 | 0.550 @ 0.80 | 0.389 ± 0.013 | 6.0 | 10/10/11 | 0.720 ± 0.036 | 0.168 | 0.497 | 0.38 |
| adam-tanh-rep8-e100 | 0.270 ± 0.057 | 0.523 ± 0.023 | 0.485 @ 0.76 | 0.270 ± 0.057 | 5.7 | 13/18/13 | 0.534 ± 0.010 | 0.204 | 0.396 | 0.37 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.898 ± 0.004 | 0.895 ± 0.002 | 0.963 @ 0.95 | 0.898 ± 0.004 | 7.0 | 10/10/10 | 0.943 ± 0.007 | 0.234 | 0.494 | 0.36 |
| momentum-tanh-rep1-alpha0.05 | 0.908 ± 0.007 | 0.901 ± 0.004 | 0.966 @ 0.95 | 0.908 ± 0.007 | 7.0 | 10/10/10 | 0.959 ± 0.005 | 0.189 | 0.624 | 0.41 |
| momentum-tanh-rep1-alpha0.2 | 0.879 ± 0.048 | 0.891 ± 0.025 | 0.942 @ 0.94 | 0.879 ± 0.048 | 6.7 | 11/12/10 | 0.894 ± 0.025 | 0.168 | 0.645 | 0.38 |
| momentum-tanh-rep0.75 | 0.903 ± 0.027 | 0.900 ± 0.013 | 0.956 @ 0.95 | 0.903 ± 0.027 | 7.0 | 10/11/10 | 0.932 ± 0.029 | 0.179 | 0.645 | 0.38 |
| momentum-tanh-rep1.5 | 0.896 ± 0.027 | 0.898 ± 0.014 | 0.946 @ 0.95 | 0.896 ± 0.027 | 7.3 | 10/11/11 | 0.929 ± 0.016 | 0.189 | 0.609 | 0.36 |
| adam-tanh-rep1-adam_alpha0.5 | 0.896 ± 0.003 | 0.894 ± 0.002 | 0.968 @ 0.94 | 0.896 ± 0.003 | 6.0 | 10/10/10 | 0.948 ± 0.003 | 0.191 | 0.613 | 0.19 |
| adam-tanh-rep1-adam_alpha2 | 0.923 ± 0.003 | 0.910 ± 0.003 | 0.959 @ 0.97 | 0.923 ± 0.003 | 7.0 | 10/10/10 | 0.970 ± 0.003 | 0.161 | 0.620 | 0.19 |
| adam-tanh-rep2-adam_alpha0.5 | 0.908 ± 0.006 | 0.900 ± 0.003 | 0.966 @ 0.95 | 0.908 ± 0.006 | 6.3 | 10/10/10 | 0.952 ± 0.003 | 0.196 | 0.574 | 0.19 |
| adam-tanh-rep2-adam_alpha2 | 0.931 ± 0.001 | 0.916 ± 0.001 | 0.956 @ 0.98 | 0.931 ± 0.001 | 6.7 | 10/10/10 | 0.974 ± 0.001 | 0.178 | 0.564 | 0.18 |
| adam-tanh-rep1-init0.5 | 0.913 ± 0.002 | 0.903 ± 0.001 | 0.963 @ 0.96 | 0.913 ± 0.002 | 6.7 | 10/10/10 | 0.961 ± 0.003 | 0.180 | 0.614 | 0.20 |
| adam-tanh-rep1-init1 | 0.925 ± 0.002 | 0.911 ± 0.001 | 0.961 @ 0.97 | 0.925 ± 0.002 | 6.7 | 10/10/10 | 0.971 ± 0.001 | 0.167 | 0.654 | 0.19 |
| adam-tanh-rep1-init2 | 0.884 ± 0.001 | 0.894 ± 0.001 | 0.936 @ 0.95 | 0.884 ± 0.001 | 6.7 | 11/11/11 | 0.952 ± 0.004 | 0.148 | 0.737 | 0.18 |
| adam-tanh-rep2-init0.5 | 0.903 ± 0.031 | 0.900 ± 0.015 | 0.955 @ 0.95 | 0.903 ± 0.031 | 7.0 | 10/10/11 | 0.924 ± 0.029 | 0.191 | 0.574 | 0.20 |
| adam-tanh-rep2-init1 | 0.910 ± 0.030 | 0.905 ± 0.015 | 0.955 @ 0.96 | 0.910 ± 0.030 | 6.3 | 10/10/11 | 0.931 ± 0.030 | 0.180 | 0.611 | 0.18 |
| adam-tanh-rep2-init2 | 0.668 ± 0.229 | 0.801 ± 0.093 | 0.893 @ 0.83 | 0.668 ± 0.229 | 6.3 | 17/11/13 | 0.533 ± 0.201 | 0.162 | 0.678 | 0.18 |
| default-e100 | 0.909 ± 0.007 | 0.902 ± 0.004 | 0.960 @ 0.96 | 0.909 ± 0.007 | 7.0 | 10/10/10 | 0.955 ± 0.005 | 0.243 | 0.531 | 0.70 |
| momentum-clip-rep2-e100 | 0.836 ± 0.052 | 0.867 ± 0.024 | 0.929 @ 0.92 | 0.836 ± 0.052 | 7.0 | 11/13/11 | 0.864 ± 0.055 | 0.239 | 0.520 | 0.66 |
| momentum-tanh-rep1-e100 | 0.862 ± 0.029 | 0.881 ± 0.015 | 0.934 @ 0.94 | 0.862 ± 0.029 | 6.7 | 12/11/11 | 0.926 ± 0.031 | 0.181 | 0.649 | 0.76 |
| adam-tanh-rep1-e100 | 0.897 ± 0.026 | 0.899 ± 0.014 | 0.945 @ 0.96 | 0.897 ± 0.026 | 7.0 | 11/10/11 | 0.936 ± 0.017 | 0.178 | 0.629 | 0.38 |
| adam-tanh-rep2-e100 | 0.783 ± 0.149 | 0.849 ± 0.062 | 0.917 @ 0.90 | 0.783 ± 0.149 | 6.7 | 15/11/11 | 0.700 ± 0.125 | 0.193 | 0.573 | 0.36 |
| adam-tanh-rep8-e100 | 0.849 ± 0.032 | 0.870 ± 0.017 | 0.935 @ 0.92 | 0.849 ± 0.032 | 7.0 | 11/12/12 | 0.838 ± 0.033 | 0.240 | 0.426 | 0.34 |

**fashion**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| adam-tanh-rep2-adam_alpha2-e100 | 0.401 ± 0.009 | 0.576 ± 0.003 | 0.542 @ 0.82 | 0.401 ± 0.009 | 5.3 | 10/10/11 | 0.720 ± 0.057 | 0.158 | 0.504 | 0.38 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| adam-tanh-rep2-adam_alpha2-e100 | 0.686 ± 0.201 | 0.810 ± 0.082 | 0.889 @ 0.85 | 0.686 ± 0.201 | 6.3 | 11/13/17 | 0.572 ± 0.179 | 0.178 | 0.599 | 0.35 |

## 12-dimensional embedding (`--node-embedding-dim 12`)

**fashion**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.296 ± 0.026 | 0.525 ± 0.008 | 0.547 @ 0.73 | 0.335 ± 0.003 | 7.3 | 7/11/12 | 0.563 ± 0.085 | 0.220 | 0.422 | 0.42 |
| momentum-clip-rep2 | 0.305 ± 0.036 | 0.536 ± 0.015 | 0.546 @ 0.74 | 0.323 ± 0.019 | 6.7 | 9/12/11 | 0.585 ± 0.039 | 0.226 | 0.428 | 0.46 |
| momentum-tanh-rep1 | 0.337 ± 0.009 | 0.563 ± 0.002 | 0.561 @ 0.74 | 0.337 ± 0.009 | 6.3 | 11/10/7 | 0.584 ± 0.110 | 0.165 | 0.573 | 0.47 |
| adam-tanh-rep1 | 0.330 ± 0.008 | 0.559 ± 0.005 | 0.613 @ 0.71 | 0.330 ± 0.008 | 5.7 | 10/10/9 | 0.640 ± 0.048 | 0.170 | 0.587 | 0.28 |
| adam-tanh-rep2-adam_alpha2 | 0.353 ± 0.034 | 0.556 ± 0.014 | 0.552 @ 0.78 | 0.353 ± 0.034 | 6.0 | 9/13/10 | 0.598 ± 0.041 | 0.181 | 0.508 | 0.23 |
| adam-tanh-rep8 | 0.259 ± 0.095 | 0.531 ± 0.032 | 0.478 @ 0.74 | 0.355 ± 0.027 | 6.7 | 17/9/22 | 0.495 ± 0.019 | 0.221 | 0.398 | 0.23 |
| adam-tanh-rep2-hn4 | 0.288 ± 0.104 | 0.546 ± 0.043 | 0.498 @ 0.75 | 0.370 ± 0.038 | 6.3 | 23/5/10 | 0.592 ± 0.149 | 0.241 | 0.341 | 0.41 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.895 ± 0.003 | 0.896 ± 0.001 | 0.966 @ 0.94 | 0.895 ± 0.003 | 6.7 | 10/10/10 | 0.948 ± 0.002 | 0.269 | 0.503 | 0.45 |
| momentum-clip-rep2 | 0.904 ± 0.017 | 0.900 ± 0.008 | 0.960 @ 0.95 | 0.904 ± 0.017 | 7.3 | 10/11/10 | 0.937 ± 0.021 | 0.268 | 0.481 | 0.45 |
| momentum-tanh-rep1 | 0.869 ± 0.001 | 0.885 ± 0.001 | 0.948 @ 0.93 | 0.869 ± 0.001 | 7.0 | 11/11/11 | 0.959 ± 0.000 | 0.208 | 0.646 | 0.46 |
| adam-tanh-rep1 | 0.883 ± 0.028 | 0.891 ± 0.013 | 0.951 @ 0.94 | 0.883 ± 0.028 | 6.7 | 10/11/11 | 0.923 ± 0.018 | 0.210 | 0.623 | 0.24 |
| adam-tanh-rep2-adam_alpha2 | 0.821 ± 0.050 | 0.865 ± 0.022 | 0.931 @ 0.90 | 0.821 ± 0.050 | 7.0 | 12/13/11 | 0.818 ± 0.060 | 0.202 | 0.601 | 0.21 |
| adam-tanh-rep8 | 0.715 ± 0.096 | 0.815 ± 0.040 | 0.914 @ 0.86 | 0.715 ± 0.096 | 6.0 | 12/15/13 | 0.651 ± 0.065 | 0.260 | 0.465 | 0.23 |
| adam-tanh-rep2-hn4 | 0.891 ± 0.003 | 0.890 ± 0.002 | 0.968 @ 0.94 | 0.891 ± 0.003 | 6.7 | 10/10/10 | 0.940 ± 0.003 | 0.287 | 0.408 | 0.37 |

## Layout time with and without the lookup table

Median of 5 runs from the same init (`benchmarks/layout_timing.py`). The
machine was shared with another benchmark session during this run (load
average 6-15), so the 12-thread column in particular is noisy; the 1-thread
column is the more reliable comparison. `-lut`: `use_lookup_table=True`;
`hn0.25`: hard negatives with range n/4.

| data | epochs | config | 12 threads (s) | 1 thread (s) |
|---|---|---|---|---|
| mnist | 50 | default | 0.36 | 1.08 |
| mnist | 50 | momentum-clip-rep8 | 0.32 | 1.16 |
| mnist | 50 | momentum-tanh-rep1 | 0.40 | 1.65 |
| mnist | 50 | momentum-tanh-rep1-lut | 0.37 | 1.41 |
| mnist | 50 | momentum-tanh-rep8 | 0.37 | 1.47 |
| mnist | 50 | momentum-tanh-rep8-lut | 0.33 | 1.35 |
| mnist | 50 | adam-clip-rep1 | 0.13 | 0.75 |
| mnist | 50 | adam-tanh-rep1 | 0.19 | 1.12 |
| mnist | 50 | adam-tanh-rep1-lut | 0.16 | 0.87 |
| mnist | 50 | adam-tanh-rep8 | 0.18 | 0.95 |
| mnist | 50 | adam-tanh-rep8-lut | 0.15 | 0.79 |
| mnist | 50 | adam-tanh-rep8-hn0.25 | 0.28 | 1.24 |
| mnist | 50 | adam-tanh-rep8-hn0.25-excl | 0.35 | 1.40 |
| mnist | 200 | default | 1.32 | 4.86 |
| mnist | 200 | momentum-clip-rep8 | 1.27 | 4.08 |
| mnist | 200 | momentum-tanh-rep1 | 1.46 | 5.64 |
| mnist | 200 | momentum-tanh-rep1-lut | 1.40 | 5.24 |
| mnist | 200 | momentum-tanh-rep8 | 1.42 | 5.95 |
| mnist | 200 | momentum-tanh-rep8-lut | 1.76 | 5.62 |
| mnist | 200 | adam-clip-rep1 | 0.59 | 3.69 |
| mnist | 200 | adam-tanh-rep1 | 0.80 | 5.62 |
| mnist | 200 | adam-tanh-rep1-lut | 0.79 | 3.79 |
| mnist | 200 | adam-tanh-rep8 | 0.69 | 4.73 |
| mnist | 200 | adam-tanh-rep8-lut | 0.79 | 3.63 |
| mnist | 200 | adam-tanh-rep8-hn0.25 | 1.80 | 5.56 |
| mnist | 200 | adam-tanh-rep8-hn0.25-excl | 1.51 | 6.72 |
| fashion | 50 | default | 0.36 | 1.60 |
| fashion | 50 | momentum-clip-rep8 | 0.46 | 1.93 |
| fashion | 50 | momentum-tanh-rep1 | 0.51 | 1.95 |
| fashion | 50 | momentum-tanh-rep1-lut | 0.47 | 1.63 |
| fashion | 50 | momentum-tanh-rep8 | 0.40 | 1.94 |
| fashion | 50 | momentum-tanh-rep8-lut | 0.59 | 1.69 |
| fashion | 50 | adam-clip-rep1 | 0.16 | 0.95 |
| fashion | 50 | adam-tanh-rep1 | 0.20 | 1.19 |
| fashion | 50 | adam-tanh-rep1-lut | 0.17 | 0.92 |
| fashion | 50 | adam-tanh-rep8 | 0.19 | 1.11 |
| fashion | 50 | adam-tanh-rep8-lut | 0.40 | 1.31 |
| fashion | 50 | adam-tanh-rep8-hn0.25 | 0.37 | 1.56 |
| fashion | 50 | adam-tanh-rep8-hn0.25-excl | 0.40 | 1.70 |
| fashion | 200 | default | 1.70 | 6.02 |
| fashion | 200 | momentum-clip-rep8 | 1.67 | 6.00 |
| fashion | 200 | momentum-tanh-rep1 | 1.93 | 7.24 |
| fashion | 200 | momentum-tanh-rep1-lut | 1.55 | 6.79 |
| fashion | 200 | momentum-tanh-rep8 | 1.55 | 6.90 |
| fashion | 200 | momentum-tanh-rep8-lut | 1.53 | 6.65 |
| fashion | 200 | adam-clip-rep1 | 0.81 | 3.25 |
| fashion | 200 | adam-tanh-rep1 | 0.96 | 4.29 |
| fashion | 200 | adam-tanh-rep1-lut | 0.67 | 3.48 |
| fashion | 200 | adam-tanh-rep8 | 0.91 | 3.92 |
| fashion | 200 | adam-tanh-rep8-lut | 0.66 | 3.53 |
| fashion | 200 | adam-tanh-rep8-hn0.25 | 1.25 | 5.22 |
| fashion | 200 | adam-tanh-rep8-hn0.25-excl | 1.42 | 6.18 |
