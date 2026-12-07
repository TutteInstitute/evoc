# Recursive initialization (UMAP) against EVoC's label propagation

Can UMAP's recursive init, ported to EVoC, beat EVoC's label-propagation
init on quality and consistency? The comparison is on top of the
current defaults: Adam, tanh, strength 4, 200 epochs, uniform persistence
weighting.

## Findings

**The default init is unchanged (`node_embedding_init="label_prop"`).
`node_embedding_init="recursive"` is available as an option.**

1. **The recursive init is better before the layout, but the layout hides
   most of the difference.**
   - Clustering the initial coordinates directly, it beats label propagation
     on all six sets at 4-D: AMI 0.89 vs 0.88 on MNIST, 0.60 vs 0.57 on
     Fashion, 0.61 vs 0.58 on TMS FACS, 0.65 vs 0.62 on TMS droplet, 0.59 vs
     0.55 on DBpedia, 0.78 vs 0.75 on CIFAR-100 (table C).
   - After the 200-epoch Adam layout, most configurations are within seed
     noise of the default (table A, 6 seeds, 15 seed pairs).
2. **UMAP's own settings (coarsening ratio 4) are not better than the
   default.** With 6 seeds they are level on AMI. Seed agreement is the same
   or lower: CIFAR-100 0.53 against 0.60, TMS FACS 0.39 against 0.42.
3. **Gradual coarsening by 2 (`coarsening_ratio=2`) is the most consistent
   variant.**
   - 4-D, 6 seeds: never clearly worse than the default.
   - It is better on MNIST (AMI 0.924 against 0.919, seed ARI 0.99 ± 0.00
     against 0.97 ± 0.03) and on TMS FACS (0.689 / 0.47 against 0.679 /
     0.42).
   - At 12-D it is better on TMS droplet (0.662 / 0.42 against 0.628 / 0.35)
     and DBpedia (0.693 / 0.46 against 0.689 / 0.41), and slightly lower on
     Fashion and TMS FACS AMI.
   - Its init takes 3-4 times as long: 0.97 s against 0.24 s on MNIST,
     3.2 s against 0.97 s on DBpedia. That adds 10-20% to a whole fit.
4. **Cheaper variants trade the consistency back.**
   - EVoC's √n first level (`first_level="sqrt"`) is the cheapest init:
     about half the time of label propagation, or a quarter on DBpedia.
     It is level with the default on AMI and seed agreement.
   - √n followed by ratio 2 keeps the MNIST consistency (0.99). It loses on
     TMS FACS (0.648) and on Fashion's seed agreement (0.68 ± 0.16).
   - Halving the coarse epochs with ratio 2 is level with the default
     everywhere.
5. **A better init does not buy fewer layout epochs.** At 4-D, the
   recursive init with 100 epochs matches 200 epochs from label propagation
   on MNIST, Fashion and CIFAR-100. It is worse on DBpedia (AMI 0.666
   against 0.694) and TMS FACS (0.611 against 0.687). At 12-D it is worse on
   most sets (table B, `recursive-e100`). So the layout time can't be
   recovered this way.
6. **Smaller options:**
   - Procrustes alignment to the anchor does not help consistency, which is
     expected since clustering ignores rotations. Seed ARI with and without
     it (ratio 4, 3 seeds): 0.96 / 0.99 on MNIST, 0.36 / 0.42 on TMS FACS,
     0.48 / 0.42 on TMS droplet, 0.40 / 0.39 on DBpedia. It stays on, as in
     UMAP; `procrustes=False` disables it.
   - Base threshold 256 against 1,024 is slightly worse.
   - Fuzzy-union coarse weights against transition weights, and random
     against hub seeds, are within noise (table C).
7. **The automatically selected layer** (the most persistent, which
   `labels_` uses) is often much coarser than the class count on the
   single-cell sets, for every init. It doesn't separate the inits
   (table D).

**Recommendation:** keep label propagation as the default. For more
consistent clusterings on data like MNIST, offer
`node_embedding_init="recursive", node_embedding_init_kwds={"coarsening_ratio": 2}`;
it costs 0.7-2.2 s more per fit at these sizes.

## Adam layout speed-up (on by default)

Adam epochs are a single block, so rows can be processed in any order. They
are now scheduled dynamically: workers claim 64-row chunks from an atomic
counter, as in UMAP 4bb3590, rather than a static `prange` split. That keeps
both the M2's performance and efficiency cores busy. Results are
bit-identical to the static split, and seeded defaults are unchanged.

| data | static (s) | dynamic (s) |
|---|---|---|
| MNIST, 200 epochs | 0.89-0.91 | 0.77-0.82 |
| DBpedia, 200 epochs | 4.75-6.08 | 3.20-4.20 |

These are layout times from 3 repeats under load. The other speed-ups in
UMAP 4bb3590 / ab9abf5 don't apply to EVoC's defaults:

- the 2-D fast path;
- memory-order visiting (EVoC's Adam already visits rows in memory order);
- the bucket sort for hard-negative windows (hard negatives are not a
  default);
- extending the radial lookup table to more paths (EVoC's table already
  covers its Adam and momentum kernels; the table is an option, not a
  default).

## What was ported (`evoc/recursive_init.py`)

From UMAP `perf/anchor_pca_blas_dispatch` (8af08a5, on top of
`perf/recursive-init-speedups2` 2e004c5, 7c9a592 and f64a423):

- **Sampled-PCA anchor.** Randomized SVD of at most 16,384 rows: L2-normalised
  for float and int8 data (EVoC's cosine geometry), unpacked bits for
  bit-packed uint8. The numba PCA is used only when a spinning threaded BLAS
  is loaded; Accelerate here uses sklearn. Missing axes are padded. Only the
  `n_components`-dimensional anchor coordinates are averaged down the levels,
  never the full-dimensional data.
- **Label propagation.** Seeded on the highest-degree hubs, stopping early
  once no labels are added. Votes are gathered in a per-thread slot table.
  The fine graph uses an absolute vote threshold of 1; transition-weighted
  coarse levels use a share threshold of 0.1.
- **Coarsening.** Gradual, by `coarsening_ratio` per level down to
  `base_init_threshold` (1,024). `first_level="sqrt"` gives EVoC's
  `8 √n` first level instead.
- **Coarse layout graphs.** Transition weights, i.e. the fuzzy union of each
  part's share of its external connections. Deeper levels are coarsened on
  them too; `coarse_layout_weights="fuzzy_union"` is the alternative.
- **Coarse layouts.** EVoC's Adam with the tanh cap at strength 4 (UMAP's
  recursive γ). Levels above 1,024 nodes draw hard negatives over half of
  the level. Smaller levels use uniform negatives and half-strength
  attraction (`SMALL_LAYOUT_ATTRACTION_SCALE`). UMAP's per-level epochs
  (50, ×√2 per coarser level) and its Adam learning-rate schedule
  (initial α 0.5, warm-up chosen by its heuristic) are kept.
- **Expansion.** Parallel `expand_layout`, then Procrustes alignment to the
  anchor (`procrustes=False` disables it).
- **Not ported.** UMAP's curve parameters (a, b) and their per-level
  "strong_to_one" schedule have no counterpart in EVoC's fixed kernel.
  `init-target-radius` (5f813ce), already ported as `init_rescale`, is
  independent of this: the recursive init's output (RMS radius about 8 on
  MNIST) is used as it is.

## Setup

- **Code:** branch `claude/track-l5-recursive-init`, stacked on #61; Apple
  M2, 12 numba threads.
- **Machine load:** other sessions' benchmarks were running (load average
  4-13). Timings are indicative; quality metrics are unaffected.
- **Data:** MNIST and Fashion-MNIST (70k); Tabula Muris Senis FACS (111k
  cells, 120 types) and droplet (245k cells, 123 types) as 512-D PCA;
  DBpedia level 3 (338k, 219 classes, MiniLM-L6); CIFAR-100 (60k, 100
  classes). See `benchmarks/make_finegrained_sets.py`.
- **Pipeline:** `evoc_clusters` defaults. The k-NN graph is shared per seed.
  Each init is computed from the random state just before the init, as
  `evoc_clusters` does.
- **Configs** (`layout_quality_eval.py --stage init`):
  - `recursive`: UMAP's settings (ratio 4);
  - `-r2` / `-r3`: `coarsening_ratio`;
  - `-sqrt`: `first_level="sqrt"`;
  - `-t256`: `base_init_threshold=256`;
  - `-noprocrustes`, `-fuzzy`, `-randomhubs`;
  - `-coarse25`: `n_embedding_epochs=25`;
  - `-e100` / `-e50`: main-layout `n_epochs`.
- **Metrics:** AMI with noise counted as a class, for the layer closest to
  the class count. Seed ARI compares the layers closest to the class count
  across seeds. Init-only quality clusters the initial coordinates with the
  same settings.

Reproduce:

```bash
E=~/.cache/evoc_bench/embeddings
ALL="mnist fashion npy:$E/tms_facs_pca512_X.npy:$E/tms_facs_pca512_y.npy npy:$E/tms_droplet_pca512_X.npy:$E/tms_droplet_pca512_y.npy npy:$E/dbpedia_minilml6v2_X.npy:$E/dbpedia_minilml6v2_y.npy npy:$E/cifar100_evoc_bench_X.npy:$E/cifar100_evoc_bench_y.npy"
python benchmarks/layout_quality_eval.py --datasets $ALL --seeds 3 --stage init --init-quality --json init_4d.json
python benchmarks/layout_quality_eval.py --datasets $ALL --seeds 6 --stage init --names default recursive recursive-r2 recursive-r3 recursive-sqrt --json init_4d_6seeds.json
python benchmarks/layout_quality_eval.py --datasets $ALL --seeds 3 --node-embedding-dim 12 --stage init --names default recursive recursive-r2 recursive-r3 recursive-sqrt recursive-randomhubs recursive-e100 --init-quality --json init_12d.json
python benchmarks/summarize_layout_eval.py init_4d.json
```

## Results

### A. 4-D, 6 seeds: AMI of the layer closest to the class count / seed-to-seed ARI (mean ± std over the 15 seed pairs)

| init | MNIST | Fashion | TMS FACS | TMS droplet | DBpedia | CIFAR-100 |
|---|---|---|---|---|---|---|
| default | 0.919 / 0.97 ± 0.03 | 0.580 / 0.75 ± 0.08 | 0.679 / 0.42 ± 0.06 | 0.658 / 0.41 ± 0.04 | 0.691 / 0.43 ± 0.04 | 0.822 / 0.60 ± 0.03 |
| recursive | 0.920 / 0.97 ± 0.02 | 0.587 / 0.73 ± 0.08 | 0.666 / 0.39 ± 0.07 | 0.662 / 0.46 ± 0.02 | 0.685 / 0.42 ± 0.04 | 0.824 / 0.53 ± 0.10 |
| recursive-r2 | 0.924 / 0.99 ± 0.00 | 0.579 / 0.74 ± 0.08 | 0.689 / 0.47 ± 0.10 | 0.655 / 0.43 ± 0.05 | 0.690 / 0.43 ± 0.05 | 0.824 / 0.60 ± 0.06 |
| recursive-r3 | 0.923 / 0.98 ± 0.00 | 0.584 / 0.65 ± 0.10 | 0.670 / 0.40 ± 0.09 | 0.660 / 0.45 ± 0.02 | 0.686 / 0.40 ± 0.04 | 0.813 / 0.50 ± 0.09 |
| recursive-sqrt | 0.919 / 0.97 ± 0.02 | 0.574 / 0.68 ± 0.08 | 0.673 / 0.40 ± 0.07 | 0.658 / 0.42 ± 0.05 | 0.693 / 0.44 ± 0.03 | 0.820 / 0.55 ± 0.06 |
| recursive-r2-coarse25 | 0.919 / 0.97 ± 0.02 | 0.576 / 0.74 ± 0.06 | 0.699 / 0.42 ± 0.11 | 0.659 / 0.41 ± 0.04 | 0.687 / 0.43 ± 0.04 | 0.823 / 0.59 ± 0.03 |
| recursive-sqrt-r2 | 0.922 / 0.99 ± 0.00 | 0.578 / 0.68 ± 0.16 | 0.648 / 0.43 ± 0.05 | 0.664 / 0.44 ± 0.04 | 0.683 / 0.40 ± 0.04 | 0.821 / 0.58 ± 0.03 |

### B. 12-D (`--node-embedding-dim 12`), 3 seeds: AMI / seed ARI / AMI of the initialization itself

| init | MNIST | Fashion | TMS FACS | TMS droplet | DBpedia | CIFAR-100 |
|---|---|---|---|---|---|---|
| default | 0.917 / 0.95 / 0.88 | 0.588 / 0.72 / 0.55 | 0.670 / 0.33 / 0.61 | 0.628 / 0.35 / 0.63 | 0.689 / 0.41 / 0.56 | 0.824 / 0.60 / 0.75 |
| recursive | 0.923 / 0.99 / 0.88 | 0.581 / 0.72 / 0.58 | 0.676 / 0.37 / 0.52 | 0.647 / 0.41 / 0.62 | 0.686 / 0.44 / 0.58 | 0.822 / 0.56 / 0.79 |
| recursive-r2 | 0.923 / 0.99 / 0.89 | 0.581 / 0.70 / 0.54 | 0.663 / 0.41 / 0.62 | 0.662 / 0.42 / 0.59 | 0.693 / 0.46 / 0.59 | 0.825 / 0.60 / 0.78 |
| recursive-r3 | 0.923 / 0.98 / 0.88 | 0.584 / 0.64 / 0.60 | 0.626 / 0.37 / 0.54 | 0.642 / 0.37 / 0.63 | 0.685 / 0.48 / 0.57 | 0.816 / 0.51 / 0.78 |
| recursive-sqrt | 0.923 / 0.99 / 0.88 | 0.596 / 0.77 / 0.63 | 0.629 / 0.42 / 0.56 | 0.646 / 0.38 / 0.65 | 0.684 / 0.38 / 0.57 | 0.822 / 0.57 / 0.76 |
| recursive-sqrt-r2 | 0.916 / 0.96 / 0.89 | 0.613 / 0.77 / 0.62 | 0.647 / 0.36 / 0.63 | 0.642 / 0.38 / 0.64 | 0.686 / 0.41 / 0.54 | 0.827 / 0.54 / 0.80 |
| recursive-randomhubs | 0.904 / 0.97 / 0.90 | 0.594 / 0.83 / 0.60 | 0.639 / 0.38 / 0.59 | 0.647 / 0.35 / 0.63 | 0.685 / 0.49 / 0.58 | 0.821 / 0.55 / 0.77 |
| recursive-e100 | 0.923 / 0.98 / 0.88 | 0.589 / 0.67 / 0.58 | 0.635 / 0.39 / 0.52 | 0.641 / 0.37 / 0.62 | 0.672 / 0.45 / 0.58 | 0.815 / 0.54 / 0.79 |

### C. 4-D, 3 seeds, all options: AMI / seed ARI / init-only AMI

| init | MNIST | Fashion | TMS FACS | TMS droplet | DBpedia | CIFAR-100 |
|---|---|---|---|---|---|---|
| default | 0.914 / 0.95 / 0.88 | 0.572 / 0.71 / 0.57 | 0.687 / 0.42 / 0.58 | 0.650 / 0.39 / 0.62 | 0.694 / 0.44 / 0.55 | 0.821 / 0.58 / 0.75 |
| recursive | 0.916 / 0.96 / 0.89 | 0.584 / 0.67 / 0.60 | 0.653 / 0.36 / 0.61 | 0.660 / 0.48 / 0.65 | 0.689 / 0.40 / 0.58 | 0.820 / 0.47 / 0.78 |
| recursive-r2 | 0.924 / 0.99 / 0.89 | 0.580 / 0.82 / 0.57 | 0.676 / 0.38 / 0.68 | 0.654 / 0.40 / 0.62 | 0.693 / 0.45 / 0.61 | 0.823 / 0.56 / 0.72 |
| recursive-r3 | 0.924 / 0.98 / 0.89 | 0.577 / 0.60 / 0.61 | 0.670 / 0.38 / 0.62 | 0.660 / 0.46 / 0.66 | 0.698 / 0.42 / 0.58 | 0.811 / 0.47 / 0.77 |
| recursive-sqrt | 0.922 / 0.98 / 0.88 | 0.587 / 0.74 / 0.59 | 0.688 / 0.45 / 0.54 | 0.647 / 0.38 / 0.65 | 0.691 / 0.46 / 0.54 | 0.815 / 0.54 / 0.79 |
| recursive-t256 | 0.901 / 0.92 / 0.89 | 0.573 / 0.66 / 0.58 | 0.642 / 0.31 / 0.63 | 0.662 / 0.45 / 0.65 | 0.701 / 0.43 / 0.58 | 0.808 / 0.51 / 0.77 |
| recursive-noprocrustes | 0.923 / 0.98 / 0.88 | 0.590 / 0.70 / 0.59 | 0.636 / 0.42 / 0.61 | 0.655 / 0.42 / 0.63 | 0.675 / 0.39 / 0.54 | 0.814 / 0.49 / 0.80 |
| recursive-fuzzy | 0.923 / 0.99 / 0.89 | 0.583 / 0.69 / 0.57 | 0.652 / 0.38 / 0.67 | 0.660 / 0.48 / 0.64 | 0.693 / 0.44 / 0.61 | 0.819 / 0.54 / 0.78 |
| recursive-randomhubs | 0.924 / 0.98 / 0.89 | 0.595 / 0.81 / 0.59 | 0.648 / 0.37 / 0.61 | 0.662 / 0.44 / 0.64 | 0.692 / 0.42 / 0.60 | 0.820 / 0.54 / 0.79 |
| default-e100 | 0.911 / 0.94 / 0.88 | 0.585 / 0.79 / 0.57 | 0.668 / 0.38 / 0.58 | 0.668 / 0.42 / 0.62 | 0.676 / 0.43 / 0.55 | 0.810 / 0.56 / 0.75 |
| recursive-e100 | 0.919 / 0.98 / 0.89 | 0.578 / 0.72 / 0.60 | 0.611 / 0.40 / 0.61 | 0.649 / 0.42 / 0.65 | 0.666 / 0.38 / 0.58 | 0.821 / 0.49 / 0.78 |
| recursive-e50 | 0.905 / 0.94 / 0.89 | 0.591 / 0.74 / 0.60 | 0.640 / 0.39 / 0.61 | 0.625 / 0.38 / 0.65 | 0.640 / 0.36 / 0.58 | 0.806 / 0.50 / 0.78 |

### D. 4-D, 3 seeds: auto-selected (most persistent) layer, ARI / AMI (clusters per seed)

| init | MNIST | Fashion | TMS FACS | TMS droplet | DBpedia | CIFAR-100 |
|---|---|---|---|---|---|---|
| default | 0.922 / 0.914 (11/10/10) | 0.397 / 0.572 (10/10/13) | 0.570 / 0.751 (41/21/21) | 0.152 / 0.576 (2/113/67) | 0.125 / 0.702 (74/101/78) | 0.394 / 0.821 (96/102/93) |
| recursive | 0.928 / 0.916 (10/11/10) | 0.419 / 0.584 (12/10/11) | 0.527 / 0.727 (11/29/22) | 0.249 / 0.566 (5/5/6) | 0.131 / 0.705 (73/118/83) | 0.419 / 0.820 (79/89/113) |
| recursive-r2 | 0.939 / 0.924 (10/10/10) | 0.402 / 0.569 (11/11/5) | 0.487 / 0.714 (22/9/14) | 0.207 / 0.660 (110/93/13) | 0.141 / 0.709 (74/99/89) | 0.420 / 0.823 (86/88/99) |
| recursive-sqrt | 0.938 / 0.922 (10/10/10) | 0.417 / 0.587 (11/11/10) | 0.525 / 0.723 (16/47/15) | 0.311 / 0.601 (10/5/5) | 0.130 / 0.704 (99/75/98) | 0.370 / 0.815 (90/104/98) |

### E. 4-D, 3 seeds: k-NN preservation (k = 15) / init time (s) / whole-fit time (s)

| init | MNIST | Fashion | TMS FACS | TMS droplet | DBpedia | CIFAR-100 |
|---|---|---|---|---|---|---|
| default | 0.201 / 0.33 / 2.91 | 0.175 / 0.38 / 3.84 | 0.081 / 0.39 / 4.68 | 0.079 / 0.67 / 8.86 | 0.122 / 0.96 / 11.40 | 0.164 / 0.28 / 2.33 |
| recursive | 0.203 / 0.37 / 2.84 | 0.171 / 0.51 / 3.81 | 0.081 / 0.49 / 4.92 | 0.078 / 0.75 / 8.59 | 0.122 / 1.02 / 11.91 | 0.164 / 0.27 / 2.18 |
| recursive-r2 | 0.205 / 1.64 / 4.34 | 0.173 / 1.15 / 4.24 | 0.079 / 1.81 / 6.48 | 0.078 / 2.20 / 10.28 | 0.122 / 3.18 / 13.85 | 0.164 / 0.73 / 2.61 |
| recursive-r3 | 0.206 / 0.55 / 3.56 | 0.168 / 0.44 / 3.46 | 0.080 / 0.75 / 5.31 | 0.078 / 0.99 / 9.08 | 0.122 / 1.45 / 11.99 | 0.163 / 0.37 / 2.25 |
| recursive-sqrt | 0.203 / 0.13 / 3.12 | 0.168 / 0.12 / 3.18 | 0.080 / 0.23 / 4.69 | 0.079 / 0.18 / 8.11 | 0.122 / 0.26 / 11.30 | 0.163 / 0.13 / 2.03 |
| recursive-e100 | 0.199 / 0.37 / 2.62 | 0.165 / 0.51 / 3.43 | 0.079 / 0.49 / 3.99 | 0.076 / 0.75 / 7.62 | 0.120 / 1.02 / 10.37 | 0.163 / 0.27 / 1.91 |
| default-e100 | 0.200 / 0.33 / 2.82 | 0.174 / 0.38 / 3.70 | 0.081 / 0.39 / 3.89 | 0.080 / 0.67 / 7.27 | 0.123 / 0.96 / 10.35 | 0.169 / 0.28 / 1.98 |

### F. Init time, median of 3 runs after warm-up (s; machine load about 5)

| data | label_prop | recursive | r2 | r3 | sqrt | r2-coarse25 | sqrt-r2 |
|---|---|---|---|---|---|---|---|
| MNIST (70k) | 0.24 | 0.34 | 0.97 | 0.41 | 0.12 | 0.60 | 0.17 |
| TMS droplet (245k) | 0.65 | 0.73 | 2.33 | 1.00 | 0.20 | 1.62 | 0.27 |
| DBpedia (338k) | 0.97 | 1.03 | 3.20 | 1.47 | 0.27 | 2.08 | 0.35 |


<details><summary>init_4d: full tables</summary>


**cifar100_evoc_bench_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.394 ± 0.034 | 0.821 ± 0.004 | 0.764 @ 0.88 | 0.902 | 0.394 ± 0.034 | 4.3 | 96/102/93 | 0.582 ± 0.016 | 0.164 | 0.809 | 0.52 | 0.394 / 0.821 (96/102/93) | 0.28 | 2.33 | 0.201 / 0.751 |
| recursive | 0.419 ± 0.100 | 0.820 ± 0.014 | 0.736 @ 0.89 | 0.895 | 0.419 ± 0.100 | 5.0 | 79/89/113 | 0.466 ± 0.120 | 0.164 | 0.795 | 0.51 | 0.419 / 0.820 (79/89/113) | 0.27 | 2.18 | 0.233 / 0.782 |
| recursive-r2 | 0.420 ± 0.068 | 0.823 ± 0.009 | 0.751 @ 0.88 | 0.899 | 0.420 ± 0.068 | 5.0 | 86/88/99 | 0.565 ± 0.084 | 0.164 | 0.799 | 0.53 | 0.420 / 0.823 (86/88/99) | 0.73 | 2.61 | 0.099 / 0.717 |
| recursive-r3 | 0.349 ± 0.060 | 0.811 ± 0.011 | 0.767 @ 0.86 | 0.901 | 0.349 ± 0.060 | 4.7 | 114/89/95 | 0.474 ± 0.076 | 0.163 | 0.803 | 0.50 | 0.349 / 0.811 (114/89/95) | 0.37 | 2.25 | 0.196 / 0.770 |
| recursive-sqrt | 0.370 ± 0.037 | 0.815 ± 0.006 | 0.755 @ 0.87 | 0.898 | 0.370 ± 0.037 | 5.3 | 90/104/98 | 0.541 ± 0.033 | 0.163 | 0.800 | 0.50 | 0.370 / 0.815 (90/104/98) | 0.13 | 2.03 | 0.340 / 0.788 |
| recursive-t256 | 0.312 ± 0.032 | 0.808 ± 0.007 | 0.794 @ 0.85 | 0.906 | 0.312 ± 0.032 | 5.0 | 102/111/103 | 0.508 ± 0.013 | 0.163 | 0.809 | 0.50 | 0.312 / 0.808 (102/111/103) | 0.30 | 2.19 | 0.198 / 0.774 |
| recursive-noprocrustes | 0.362 ± 0.059 | 0.814 ± 0.012 | 0.772 @ 0.87 | 0.901 | 0.362 ± 0.059 | 5.0 | 92/97/114 | 0.490 ± 0.038 | 0.163 | 0.804 | 0.51 | 0.362 / 0.814 (92/97/114) | 0.26 | 2.16 | 0.300 / 0.796 |
| recursive-fuzzy | 0.374 ± 0.039 | 0.819 ± 0.004 | 0.779 @ 0.87 | 0.905 | 0.374 ± 0.039 | 5.0 | 88/99/96 | 0.539 ± 0.027 | 0.164 | 0.808 | 0.51 | 0.374 / 0.819 (88/99/96) | 0.35 | 2.26 | 0.205 / 0.785 |
| recursive-randomhubs | 0.387 ± 0.009 | 0.820 ± 0.002 | 0.764 @ 0.87 | 0.901 | 0.387 ± 0.009 | 5.0 | 95/98/93 | 0.544 ± 0.031 | 0.164 | 0.803 | 0.50 | 0.387 / 0.820 (95/98/93) | 0.24 | 2.13 | 0.246 / 0.786 |
| default-e100 | 0.325 ± 0.040 | 0.810 ± 0.008 | 0.787 @ 0.85 | 0.907 | 0.325 ± 0.040 | 5.7 | 95/96/104 | 0.563 ± 0.027 | 0.169 | 0.798 | 0.26 | 0.325 / 0.810 (95/96/104) | 0.28 | 1.98 | 0.201 / 0.751 |
| recursive-e100 | 0.408 ± 0.078 | 0.821 ± 0.010 | 0.728 @ 0.88 | 0.897 | 0.408 ± 0.078 | 5.3 | 104/78/89 | 0.488 ± 0.059 | 0.163 | 0.784 | 0.25 | 0.408 / 0.821 (104/78/89) | 0.27 | 1.91 | 0.233 / 0.782 |
| recursive-e50 | 0.315 ± 0.034 | 0.806 ± 0.005 | 0.760 @ 0.85 | 0.905 | 0.315 ± 0.034 | 4.7 | 97/96/92 | 0.498 ± 0.008 | 0.146 | 0.785 | 0.13 | 0.315 / 0.806 (97/96/92) | 0.27 | 1.83 | 0.233 / 0.782 |

**dbpedia_minilml6v2_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.066 ± 0.006 | 0.694 ± 0.003 | 0.673 @ 0.72 | 0.856 | 0.125 ± 0.011 | 7.0 | 169/221/171 | 0.444 ± 0.035 | 0.122 | 0.745 | 2.95 | 0.125 / 0.702 (74/101/78) | 0.96 | 11.40 | 0.017 / 0.552 |
| recursive | 0.061 ± 0.010 | 0.689 ± 0.007 | 0.674 @ 0.71 | 0.856 | 0.137 ± 0.011 | 7.0 | 160/248/182 | 0.402 ± 0.041 | 0.122 | 0.738 | 2.96 | 0.131 / 0.705 (73/118/83) | 1.02 | 11.91 | 0.022 / 0.585 |
| recursive-r2 | 0.064 ± 0.007 | 0.693 ± 0.005 | 0.671 @ 0.72 | 0.855 | 0.141 ± 0.010 | 6.3 | 182/224/189 | 0.453 ± 0.028 | 0.122 | 0.742 | 3.01 | 0.141 / 0.709 (74/99/89) | 3.18 | 13.85 | 0.023 / 0.606 |
| recursive-r3 | 0.073 ± 0.010 | 0.698 ± 0.004 | 0.657 @ 0.74 | 0.850 | 0.141 ± 0.018 | 6.7 | 151/166/219 | 0.420 ± 0.040 | 0.122 | 0.744 | 3.00 | 0.118 / 0.705 (151/76/99) | 1.45 | 11.99 | 0.018 / 0.579 |
| recursive-sqrt | 0.063 ± 0.002 | 0.691 ± 0.001 | 0.666 @ 0.72 | 0.853 | 0.130 ± 0.008 | 7.0 | 215/183/208 | 0.458 ± 0.004 | 0.122 | 0.747 | 3.12 | 0.130 / 0.704 (99/75/98) | 0.26 | 11.30 | 0.015 / 0.535 |
| recursive-t256 | 0.080 ± 0.019 | 0.701 ± 0.011 | 0.638 @ 0.74 | 0.851 | 0.143 ± 0.008 | 6.7 | 152/162/190 | 0.426 ± 0.040 | 0.121 | 0.744 | 2.99 | 0.143 / 0.703 (66/78/81) | 1.17 | 12.00 | 0.021 / 0.585 |
| recursive-noprocrustes | 0.047 ± 0.009 | 0.675 ± 0.013 | 0.688 @ 0.69 | 0.861 | 0.134 ± 0.003 | 7.0 | 307/287/214 | 0.386 ± 0.030 | 0.122 | 0.736 | 3.08 | 0.114 / 0.698 (66/136/97) | 1.04 | 11.98 | 0.014 / 0.543 |
| recursive-fuzzy | 0.062 ± 0.006 | 0.693 ± 0.003 | 0.676 @ 0.72 | 0.857 | 0.156 ± 0.015 | 5.7 | 224/233/182 | 0.439 ± 0.021 | 0.122 | 0.744 | 3.10 | 0.118 / 0.639 (9/109/62) | 1.91 | 12.73 | 0.022 / 0.606 |
| recursive-randomhubs | 0.064 ± 0.006 | 0.692 ± 0.003 | 0.673 @ 0.72 | 0.855 | 0.146 ± 0.001 | 6.3 | 173/227/174 | 0.424 ± 0.035 | 0.120 | 0.745 | 2.94 | 0.146 / 0.708 (81/100/80) | 0.95 | 11.32 | 0.026 / 0.604 |
| default-e100 | 0.051 ± 0.011 | 0.676 ± 0.015 | 0.683 @ 0.69 | 0.859 | 0.117 ± 0.004 | 7.0 | 180/179/308 | 0.426 ± 0.043 | 0.123 | 0.725 | 1.58 | 0.094 / 0.691 (80/85/135) | 0.96 | 10.35 | 0.017 / 0.552 |
| recursive-e100 | 0.042 ± 0.008 | 0.666 ± 0.012 | 0.694 @ 0.67 | 0.864 | 0.136 ± 0.013 | 6.7 | 300/208/301 | 0.376 ± 0.029 | 0.120 | 0.722 | 1.56 | 0.111 / 0.636 (9/96/62) | 1.02 | 10.37 | 0.022 / 0.585 |
| recursive-e50 | 0.031 ± 0.004 | 0.640 ± 0.007 | 0.710 @ 0.63 | 0.868 | 0.113 ± 0.010 | 6.0 | 300/266/164 | 0.359 ± 0.047 | 0.106 | 0.695 | 0.78 | 0.078 / 0.680 (136/115/77) | 1.02 | 8.95 | 0.022 / 0.585 |

**fashion**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.397 ± 0.013 | 0.572 ± 0.011 | 0.471 @ 0.89 | 0.640 | 0.397 ± 0.013 | 7.0 | 10/10/13 | 0.710 ± 0.045 | 0.175 | 0.418 | 1.05 | 0.397 / 0.572 (10/10/13) | 0.38 | 3.84 | 0.376 / 0.573 |
| recursive | 0.419 ± 0.015 | 0.584 ± 0.007 | 0.493 @ 0.90 | 0.647 | 0.419 ± 0.015 | 7.7 | 12/10/11 | 0.668 ± 0.057 | 0.171 | 0.486 | 0.97 | 0.419 / 0.584 (12/10/11) | 0.51 | 3.81 | 0.414 / 0.599 |
| recursive-r2 | 0.424 ± 0.004 | 0.580 ± 0.005 | 0.491 @ 0.90 | 0.644 | 0.424 ± 0.004 | 7.0 | 11/11/13 | 0.825 ± 0.026 | 0.173 | 0.494 | 0.94 | 0.402 / 0.569 (11/11/5) | 1.15 | 4.24 | 0.398 / 0.575 |
| recursive-r3 | 0.394 ± 0.025 | 0.577 ± 0.022 | 0.480 @ 0.88 | 0.644 | 0.398 ± 0.019 | 6.7 | 14/12/9 | 0.598 ± 0.036 | 0.168 | 0.524 | 0.89 | 0.394 / 0.577 (14/12/9) | 0.44 | 3.46 | 0.419 / 0.609 |
| recursive-sqrt | 0.417 ± 0.001 | 0.587 ± 0.004 | 0.494 @ 0.88 | 0.655 | 0.417 ± 0.001 | 6.7 | 11/11/10 | 0.743 ± 0.032 | 0.168 | 0.494 | 0.87 | 0.417 / 0.587 (11/11/10) | 0.12 | 3.18 | 0.416 / 0.592 |
| recursive-t256 | 0.405 ± 0.009 | 0.573 ± 0.009 | 0.465 @ 0.91 | 0.636 | 0.405 ± 0.009 | 6.7 | 10/12/10 | 0.662 ± 0.036 | 0.176 | 0.401 | 1.13 | 0.345 / 0.562 (10/12/28) | 0.65 | 4.39 | 0.397 / 0.577 |
| recursive-noprocrustes | 0.428 ± 0.008 | 0.590 ± 0.004 | 0.488 @ 0.91 | 0.649 | 0.428 ± 0.008 | 6.7 | 10/12/11 | 0.703 ± 0.066 | 0.171 | 0.478 | 0.92 | 0.428 / 0.590 (10/12/11) | 0.48 | 4.24 | 0.418 / 0.588 |
| recursive-fuzzy | 0.430 ± 0.003 | 0.583 ± 0.002 | 0.498 @ 0.90 | 0.647 | 0.430 ± 0.003 | 6.7 | 11/11/12 | 0.690 ± 0.116 | 0.177 | 0.428 | 1.32 | 0.430 / 0.583 (11/11/12) | 0.80 | 4.60 | 0.361 / 0.567 |
| recursive-randomhubs | 0.421 ± 0.011 | 0.595 ± 0.003 | 0.456 @ 0.93 | 0.638 | 0.421 ± 0.011 | 6.7 | 11/9/8 | 0.814 ± 0.054 | 0.167 | 0.511 | 1.64 | 0.421 / 0.595 (11/9/8) | 0.39 | 4.61 | 0.382 / 0.586 |
| default-e100 | 0.423 ± 0.006 | 0.585 ± 0.006 | 0.513 @ 0.87 | 0.664 | 0.423 ± 0.006 | 7.3 | 10/10/11 | 0.787 ± 0.018 | 0.174 | 0.440 | 0.73 | 0.423 / 0.585 (10/10/11) | 0.38 | 3.70 | 0.376 / 0.573 |
| recursive-e100 | 0.414 ± 0.014 | 0.578 ± 0.013 | 0.509 @ 0.87 | 0.653 | 0.414 ± 0.014 | 7.3 | 10/11/12 | 0.719 ± 0.048 | 0.165 | 0.514 | 0.63 | 0.414 / 0.578 (10/11/12) | 0.51 | 3.43 | 0.414 / 0.599 |
| recursive-e50 | 0.413 ± 0.024 | 0.591 ± 0.018 | 0.511 @ 0.86 | 0.665 | 0.413 ± 0.024 | 7.0 | 10/10/12 | 0.744 ± 0.026 | 0.151 | 0.546 | 0.30 | 0.413 / 0.591 (10/10/12) | 0.51 | 3.07 | 0.414 / 0.599 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.922 ± 0.024 | 0.914 ± 0.013 | 0.941 @ 0.98 | 0.932 | 0.922 ± 0.024 | 7.3 | 11/10/10 | 0.949 ± 0.026 | 0.201 | 0.567 | 0.74 | 0.922 / 0.914 (11/10/10) | 0.33 | 2.91 | 0.878 / 0.877 |
| recursive | 0.928 ± 0.015 | 0.916 ± 0.009 | 0.943 @ 0.99 | 0.932 | 0.928 ± 0.015 | 7.0 | 10/11/10 | 0.961 ± 0.017 | 0.203 | 0.571 | 0.73 | 0.928 / 0.916 (10/11/10) | 0.37 | 2.84 | 0.899 / 0.892 |
| recursive-r2 | 0.939 ± 0.001 | 0.924 ± 0.001 | 0.946 @ 0.99 | 0.933 | 0.939 ± 0.001 | 7.3 | 10/10/10 | 0.985 ± 0.001 | 0.205 | 0.560 | 0.82 | 0.939 / 0.924 (10/10/10) | 1.64 | 4.34 | 0.895 / 0.893 |
| recursive-r3 | 0.940 ± 0.001 | 0.924 ± 0.001 | 0.946 @ 0.99 | 0.933 | 0.940 ± 0.001 | 7.0 | 10/10/10 | 0.985 ± 0.001 | 0.206 | 0.562 | 0.85 | 0.940 / 0.924 (10/10/10) | 0.55 | 3.56 | 0.886 / 0.886 |
| recursive-sqrt | 0.938 ± 0.001 | 0.922 ± 0.001 | 0.947 @ 0.99 | 0.934 | 0.938 ± 0.001 | 7.3 | 10/10/10 | 0.984 ± 0.001 | 0.203 | 0.561 | 0.89 | 0.938 / 0.922 (10/10/10) | 0.13 | 3.12 | 0.870 / 0.879 |
| recursive-t256 | 0.902 ± 0.032 | 0.901 ± 0.018 | 0.934 @ 0.97 | 0.928 | 0.902 ± 0.032 | 7.3 | 10/11/12 | 0.923 ± 0.020 | 0.202 | 0.566 | 0.81 | 0.902 / 0.901 (10/11/12) | 0.45 | 3.11 | 0.903 / 0.895 |
| recursive-noprocrustes | 0.939 ± 0.001 | 0.923 ± 0.001 | 0.947 @ 0.99 | 0.934 | 0.939 ± 0.001 | 7.7 | 10/10/10 | 0.985 ± 0.001 | 0.204 | 0.570 | 0.80 | 0.939 / 0.923 (10/10/10) | 0.43 | 3.10 | 0.875 / 0.881 |
| recursive-fuzzy | 0.939 ± 0.000 | 0.923 ± 0.001 | 0.949 @ 0.99 | 0.936 | 0.939 ± 0.000 | 6.7 | 10/10/10 | 0.985 ± 0.000 | 0.204 | 0.576 | 0.73 | 0.939 / 0.923 (10/10/10) | 0.50 | 3.00 | 0.894 / 0.891 |
| recursive-randomhubs | 0.939 ± 0.001 | 0.924 ± 0.001 | 0.947 @ 0.99 | 0.934 | 0.939 ± 0.001 | 7.3 | 10/10/10 | 0.983 ± 0.001 | 0.203 | 0.545 | 0.85 | 0.939 / 0.924 (10/10/10) | 0.32 | 3.24 | 0.883 / 0.888 |
| default-e100 | 0.919 ± 0.025 | 0.911 ± 0.014 | 0.943 @ 0.98 | 0.934 | 0.919 ± 0.025 | 8.3 | 10/10/11 | 0.943 ± 0.026 | 0.200 | 0.534 | 0.47 | 0.919 / 0.911 (10/10/11) | 0.33 | 2.82 | 0.878 / 0.877 |
| recursive-e100 | 0.935 ± 0.002 | 0.919 ± 0.002 | 0.951 @ 0.99 | 0.938 | 0.935 ± 0.002 | 7.3 | 10/10/10 | 0.977 ± 0.001 | 0.199 | 0.553 | 0.43 | 0.935 / 0.919 (10/10/10) | 0.37 | 2.62 | 0.899 / 0.892 |
| recursive-e50 | 0.915 ± 0.021 | 0.905 ± 0.013 | 0.948 @ 0.97 | 0.938 | 0.915 ± 0.021 | 6.7 | 11/10/10 | 0.942 ± 0.021 | 0.183 | 0.567 | 0.19 | 0.915 / 0.905 (11/10/10) | 0.37 | 2.49 | 0.899 / 0.892 |

**tms_droplet_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.105 ± 0.016 | 0.650 ± 0.013 | 0.377 @ 0.72 | 0.790 | 0.352 ± 0.041 | 6.3 | 103/113/146 | 0.395 ± 0.046 | 0.079 | 0.746 | 2.37 | 0.152 / 0.576 (2/113/67) | 0.67 | 8.86 | 0.106 / 0.624 |
| recursive | 0.120 ± 0.004 | 0.660 ± 0.003 | 0.394 @ 0.74 | 0.793 | 0.346 ± 0.032 | 7.3 | 104/101/114 | 0.476 ± 0.013 | 0.078 | 0.743 | 2.25 | 0.249 / 0.566 (5/5/6) | 0.75 | 8.59 | 0.150 / 0.653 |
| recursive-r2 | 0.115 ± 0.022 | 0.654 ± 0.013 | 0.390 @ 0.73 | 0.792 | 0.356 ± 0.013 | 6.7 | 110/93/147 | 0.402 ± 0.044 | 0.078 | 0.742 | 2.31 | 0.207 / 0.660 (110/93/13) | 2.20 | 10.28 | 0.089 / 0.625 |
| recursive-r3 | 0.120 ± 0.003 | 0.660 ± 0.002 | 0.393 @ 0.74 | 0.793 | 0.415 ± 0.062 | 6.7 | 103/103/110 | 0.462 ± 0.017 | 0.078 | 0.748 | 2.36 | 0.400 / 0.646 (6/13/11) | 0.99 | 9.08 | 0.151 / 0.659 |
| recursive-sqrt | 0.106 ± 0.028 | 0.647 ± 0.024 | 0.382 @ 0.72 | 0.791 | 0.381 ± 0.040 | 6.7 | 97/172/111 | 0.384 ± 0.038 | 0.079 | 0.751 | 2.27 | 0.311 / 0.601 (10/5/5) | 0.18 | 8.11 | 0.184 / 0.653 |
| recursive-t256 | 0.123 ± 0.007 | 0.662 ± 0.005 | 0.394 @ 0.74 | 0.792 | 0.315 ± 0.005 | 7.0 | 107/109/112 | 0.452 ± 0.009 | 0.078 | 0.756 | 2.35 | 0.187 / 0.585 (5/5/112) | 0.78 | 8.96 | 0.133 / 0.646 |
| recursive-noprocrustes | 0.115 ± 0.008 | 0.655 ± 0.007 | 0.382 @ 0.73 | 0.790 | 0.377 ± 0.020 | 7.0 | 102/132/114 | 0.421 ± 0.027 | 0.078 | 0.748 | 2.31 | 0.239 / 0.559 (5/5/6) | 0.69 | 8.61 | 0.113 / 0.629 |
| recursive-fuzzy | 0.120 ± 0.002 | 0.660 ± 0.002 | 0.399 @ 0.74 | 0.794 | 0.366 ± 0.027 | 6.7 | 97/116/104 | 0.476 ± 0.030 | 0.078 | 0.758 | 2.27 | 0.293 / 0.588 (7/6/5) | 1.32 | 9.14 | 0.098 / 0.641 |
| recursive-randomhubs | 0.124 ± 0.003 | 0.662 ± 0.002 | 0.388 @ 0.74 | 0.791 | 0.440 ± 0.013 | 7.3 | 109/104/114 | 0.443 ± 0.010 | 0.078 | 0.743 | 2.27 | 0.338 / 0.667 (109/11/10) | 0.64 | 8.69 | 0.132 / 0.640 |
| default-e100 | 0.148 ± 0.018 | 0.668 ± 0.006 | 0.441 @ 0.75 | 0.798 | 0.337 ± 0.014 | 6.7 | 86/104/92 | 0.422 ± 0.022 | 0.080 | 0.721 | 1.17 | 0.148 / 0.668 (86/104/92) | 0.67 | 7.27 | 0.106 / 0.624 |
| recursive-e100 | 0.112 ± 0.007 | 0.649 ± 0.005 | 0.395 @ 0.72 | 0.792 | 0.361 ± 0.019 | 7.0 | 99/106/126 | 0.415 ± 0.030 | 0.076 | 0.747 | 1.13 | 0.291 / 0.595 (6/6/6) | 0.75 | 7.62 | 0.150 / 0.653 |
| recursive-e50 | 0.084 ± 0.008 | 0.625 ± 0.006 | 0.399 @ 0.65 | 0.799 | 0.336 ± 0.005 | 6.7 | 139/163/130 | 0.381 ± 0.015 | 0.067 | 0.746 | 0.59 | 0.265 / 0.574 (6/5/5) | 0.75 | 7.25 | 0.150 / 0.653 |

**tms_facs_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.286 ± 0.078 | 0.687 ± 0.033 | 0.561 @ 0.73 | 0.797 | 0.621 ± 0.017 | 5.7 | 86/148/115 | 0.419 ± 0.046 | 0.081 | 0.785 | 1.27 | 0.570 / 0.751 (41/21/21) | 0.39 | 4.68 | 0.113 / 0.584 |
| recursive | 0.203 ± 0.057 | 0.653 ± 0.027 | 0.555 @ 0.67 | 0.794 | 0.601 ± 0.003 | 6.0 | 152/156/114 | 0.364 ± 0.046 | 0.081 | 0.781 | 1.29 | 0.527 / 0.727 (11/29/22) | 0.49 | 4.92 | 0.163 / 0.607 |
| recursive-r2 | 0.255 ± 0.087 | 0.676 ± 0.044 | 0.564 @ 0.71 | 0.798 | 0.600 ± 0.033 | 5.7 | 157/120/110 | 0.382 ± 0.127 | 0.079 | 0.784 | 1.48 | 0.487 / 0.714 (22/9/14) | 1.81 | 6.48 | 0.291 / 0.683 |
| recursive-r3 | 0.241 ± 0.072 | 0.670 ± 0.036 | 0.558 @ 0.70 | 0.796 | 0.620 ± 0.020 | 5.7 | 161/113/137 | 0.385 ± 0.077 | 0.080 | 0.781 | 1.32 | 0.608 / 0.759 (31/21/33) | 0.75 | 5.31 | 0.169 / 0.621 |
| recursive-sqrt | 0.299 ± 0.119 | 0.688 ± 0.050 | 0.612 @ 0.74 | 0.804 | 0.618 ± 0.032 | 5.3 | 167/99/86 | 0.451 ± 0.058 | 0.080 | 0.778 | 1.48 | 0.525 / 0.723 (16/47/15) | 0.23 | 4.69 | 0.067 / 0.542 |
| recursive-t256 | 0.192 ± 0.094 | 0.642 ± 0.047 | 0.562 @ 0.64 | 0.796 | 0.596 ± 0.002 | 5.7 | 166/117/163 | 0.314 ± 0.048 | 0.080 | 0.784 | 1.22 | 0.447 / 0.691 (10/19/11) | 0.54 | 4.80 | 0.197 / 0.627 |
| recursive-noprocrustes | 0.167 ± 0.021 | 0.636 ± 0.018 | 0.544 @ 0.65 | 0.791 | 0.610 ± 0.020 | 5.3 | 144/145/169 | 0.422 ± 0.027 | 0.081 | 0.764 | 1.28 | 0.459 / 0.695 (11/16/11) | 0.48 | 4.75 | 0.206 / 0.615 |
| recursive-fuzzy | 0.210 ± 0.102 | 0.652 ± 0.052 | 0.575 @ 0.68 | 0.796 | 0.594 ± 0.009 | 5.3 | 87/162/163 | 0.382 ± 0.091 | 0.081 | 0.761 | 1.33 | 0.594 / 0.756 (42/28/22) | 0.80 | 5.31 | 0.280 / 0.667 |
| recursive-randomhubs | 0.224 ± 0.123 | 0.648 ± 0.064 | 0.530 @ 0.66 | 0.793 | 0.628 ± 0.009 | 6.0 | 91/181/134 | 0.365 ± 0.079 | 0.080 | 0.776 | 1.35 | 0.579 / 0.746 (15/30/31) | 0.42 | 4.73 | 0.163 / 0.615 |
| default-e100 | 0.276 ± 0.125 | 0.668 ± 0.058 | 0.623 @ 0.71 | 0.806 | 0.587 ± 0.021 | 5.3 | 83/164/111 | 0.375 ± 0.093 | 0.081 | 0.758 | 0.64 | 0.587 / 0.755 (39/30/22) | 0.39 | 3.89 | 0.113 / 0.584 |
| recursive-e100 | 0.138 ± 0.011 | 0.611 ± 0.009 | 0.523 @ 0.61 | 0.788 | 0.594 ± 0.035 | 5.7 | 159/141/160 | 0.399 ± 0.032 | 0.079 | 0.744 | 0.63 | 0.591 / 0.751 (20/30/28) | 0.49 | 3.99 | 0.163 / 0.607 |
| recursive-e50 | 0.181 ± 0.055 | 0.640 ± 0.031 | 0.623 @ 0.62 | 0.811 | 0.576 ± 0.011 | 5.3 | 150/121/179 | 0.394 ± 0.041 | 0.073 | 0.774 | 0.30 | 0.576 / 0.748 (27/30/30) | 0.49 | 3.61 | 0.163 / 0.607 |

</details>

<details><summary>init_12d: full tables</summary>


**cifar100_evoc_bench_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.406 ± 0.007 | 0.824 ± 0.001 | 0.765 @ 0.88 | 0.904 | 0.406 ± 0.007 | 4.7 | 93/94/97 | 0.600 ± 0.013 | 0.178 | 0.811 | 0.55 | 0.406 / 0.824 (93/94/97) | 0.28 | 2.32 | 0.180 / 0.751 |
| recursive | 0.416 ± 0.033 | 0.822 ± 0.004 | 0.751 @ 0.88 | 0.900 | 0.416 ± 0.033 | 4.0 | 89/88/104 | 0.564 ± 0.061 | 0.175 | 0.808 | 0.52 | 0.416 / 0.822 (89/88/104) | 0.30 | 2.23 | 0.248 / 0.787 |
| recursive-r2 | 0.424 ± 0.028 | 0.825 ± 0.003 | 0.755 @ 0.89 | 0.902 | 0.424 ± 0.028 | 4.7 | 89/87/95 | 0.602 ± 0.026 | 0.176 | 0.802 | 0.53 | 0.424 / 0.825 (89/87/95) | 0.83 | 2.73 | 0.213 / 0.780 |
| recursive-r3 | 0.384 ± 0.067 | 0.816 ± 0.010 | 0.760 @ 0.87 | 0.900 | 0.384 ± 0.067 | 5.3 | 105/94/89 | 0.514 ± 0.058 | 0.175 | 0.810 | 0.53 | 0.384 / 0.816 (105/94/89) | 0.42 | 2.41 | 0.198 / 0.778 |
| recursive-sqrt | 0.399 ± 0.038 | 0.822 ± 0.003 | 0.761 @ 0.88 | 0.902 | 0.399 ± 0.038 | 4.3 | 88/99/95 | 0.570 ± 0.021 | 0.175 | 0.807 | 0.52 | 0.399 / 0.822 (88/99/95) | 0.15 | 2.09 | 0.257 / 0.762 |
| recursive-randomhubs | 0.393 ± 0.053 | 0.821 ± 0.007 | 0.765 @ 0.88 | 0.904 | 0.393 ± 0.053 | 4.7 | 88/102/90 | 0.553 ± 0.061 | 0.176 | 0.808 | 0.53 | 0.393 / 0.821 (88/102/90) | 0.27 | 2.16 | 0.178 / 0.771 |
| recursive-e100 | 0.362 ± 0.035 | 0.815 ± 0.004 | 0.765 @ 0.87 | 0.903 | 0.362 ± 0.035 | 5.3 | 88/96/95 | 0.536 ± 0.023 | 0.176 | 0.824 | 0.26 | 0.362 / 0.815 (88/96/95) | 0.30 | 1.93 | 0.248 / 0.787 |

**dbpedia_minilml6v2_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.066 ± 0.011 | 0.689 ± 0.007 | 0.638 @ 0.72 | 0.849 | 0.146 ± 0.008 | 6.7 | 179/195/156 | 0.413 ± 0.055 | 0.139 | 0.746 | 4.83 | 0.146 / 0.706 (79/85/73) | 1.07 | 14.98 | 0.018 / 0.560 |
| recursive | 0.059 ± 0.010 | 0.686 ± 0.008 | 0.650 @ 0.71 | 0.856 | 0.147 ± 0.005 | 7.0 | 202/184/212 | 0.441 ± 0.037 | 0.140 | 0.755 | 3.89 | 0.138 / 0.708 (96/78/98) | 1.16 | 14.08 | 0.021 / 0.584 |
| recursive-r2 | 0.070 ± 0.009 | 0.693 ± 0.004 | 0.640 @ 0.73 | 0.849 | 0.150 ± 0.018 | 7.0 | 157/177/158 | 0.458 ± 0.028 | 0.140 | 0.749 | 3.92 | 0.150 / 0.706 (75/82/74) | 3.60 | 16.79 | 0.021 / 0.594 |
| recursive-r3 | 0.054 ± 0.002 | 0.685 ± 0.002 | 0.680 @ 0.70 | 0.859 | 0.146 ± 0.014 | 6.7 | 206/206/216 | 0.483 ± 0.002 | 0.140 | 0.756 | 4.08 | 0.136 / 0.711 (98/97/99) | 1.70 | 15.07 | 0.019 / 0.568 |
| recursive-sqrt | 0.061 ± 0.014 | 0.684 ± 0.011 | 0.639 @ 0.71 | 0.851 | 0.145 ± 0.003 | 6.7 | 229/170/174 | 0.381 ± 0.037 | 0.140 | 0.745 | 4.57 | 0.133 / 0.704 (104/81/81) | 0.33 | 14.00 | 0.023 / 0.573 |
| recursive-randomhubs | 0.059 ± 0.001 | 0.685 ± 0.000 | 0.666 @ 0.71 | 0.853 | 0.142 ± 0.001 | 6.3 | 179/183/189 | 0.492 ± 0.022 | 0.140 | 0.748 | 4.50 | 0.142 / 0.706 (81/80/88) | 1.13 | 15.51 | 0.020 / 0.583 |
| recursive-e100 | 0.045 ± 0.004 | 0.672 ± 0.005 | 0.683 @ 0.68 | 0.861 | 0.133 ± 0.012 | 7.0 | 270/237/199 | 0.446 ± 0.021 | 0.143 | 0.736 | 2.31 | 0.096 / 0.631 (121/7/93) | 1.16 | 12.94 | 0.021 / 0.584 |

**fashion**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.425 ± 0.012 | 0.588 ± 0.004 | 0.491 @ 0.91 | 0.649 | 0.425 ± 0.012 | 6.7 | 14/14/13 | 0.721 ± 0.024 | 0.176 | 0.473 | 0.65 | 0.425 / 0.588 (14/14/13) | 0.27 | 2.38 | 0.325 / 0.547 |
| recursive | 0.412 ± 0.009 | 0.581 ± 0.006 | 0.498 @ 0.89 | 0.651 | 0.412 ± 0.009 | 5.7 | 14/13/13 | 0.716 ± 0.019 | 0.179 | 0.521 | 0.65 | 0.412 / 0.581 (14/13/13) | 0.37 | 2.53 | 0.388 / 0.581 |
| recursive-r2 | 0.409 ± 0.012 | 0.581 ± 0.004 | 0.504 @ 0.88 | 0.659 | 0.409 ± 0.012 | 7.0 | 15/13/12 | 0.697 ± 0.009 | 0.180 | 0.509 | 0.67 | 0.409 / 0.581 (15/13/12) | 1.05 | 3.22 | 0.317 / 0.537 |
| recursive-r3 | 0.413 ± 0.010 | 0.584 ± 0.004 | 0.487 @ 0.89 | 0.651 | 0.413 ± 0.010 | 6.7 | 14/9/13 | 0.639 ± 0.059 | 0.177 | 0.532 | 0.66 | 0.413 / 0.584 (14/9/13) | 0.45 | 2.57 | 0.410 / 0.597 |
| recursive-sqrt | 0.439 ± 0.019 | 0.596 ± 0.011 | 0.494 @ 0.92 | 0.646 | 0.439 ± 0.019 | 6.0 | 15/13/12 | 0.765 ± 0.034 | 0.177 | 0.546 | 0.66 | 0.439 / 0.596 (15/13/12) | 0.14 | 2.27 | 0.445 / 0.626 |
| recursive-randomhubs | 0.441 ± 0.007 | 0.594 ± 0.003 | 0.502 @ 0.91 | 0.646 | 0.441 ± 0.007 | 6.0 | 12/13/14 | 0.825 ± 0.024 | 0.176 | 0.564 | 0.66 | 0.441 / 0.594 (12/13/14) | 0.28 | 2.31 | 0.419 / 0.600 |
| recursive-e100 | 0.427 ± 0.033 | 0.589 ± 0.016 | 0.513 @ 0.89 | 0.662 | 0.427 ± 0.033 | 6.7 | 9/14/12 | 0.667 ± 0.087 | 0.175 | 0.520 | 0.33 | 0.427 / 0.589 (9/14/12) | 0.37 | 2.17 | 0.388 / 0.581 |

**mnist**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.925 ± 0.021 | 0.917 ± 0.011 | 0.940 @ 0.99 | 0.931 | 0.925 ± 0.021 | 6.7 | 11/10/10 | 0.954 ± 0.023 | 0.208 | 0.597 | 0.63 | 0.925 / 0.917 (11/10/10) | 0.29 | 2.54 | 0.885 / 0.881 |
| recursive | 0.939 ± 0.001 | 0.923 ± 0.001 | 0.948 @ 0.99 | 0.935 | 0.939 ± 0.001 | 6.7 | 10/10/10 | 0.986 ± 0.000 | 0.210 | 0.617 | 0.64 | 0.939 / 0.923 (10/10/10) | 0.38 | 2.51 | 0.868 / 0.878 |
| recursive-r2 | 0.939 ± 0.001 | 0.923 ± 0.001 | 0.947 @ 0.99 | 0.934 | 0.939 ± 0.001 | 7.0 | 10/10/10 | 0.985 ± 0.001 | 0.211 | 0.581 | 0.62 | 0.939 / 0.923 (10/10/10) | 1.07 | 3.30 | 0.881 / 0.887 |
| recursive-r3 | 0.939 ± 0.001 | 0.923 ± 0.001 | 0.948 @ 0.99 | 0.935 | 0.939 ± 0.001 | 7.0 | 10/10/10 | 0.985 ± 0.001 | 0.209 | 0.621 | 0.62 | 0.939 / 0.923 (10/10/10) | 0.45 | 2.62 | 0.881 / 0.884 |
| recursive-sqrt | 0.939 ± 0.000 | 0.923 ± 0.000 | 0.946 @ 0.99 | 0.933 | 0.939 ± 0.000 | 7.0 | 10/10/10 | 0.988 ± 0.001 | 0.209 | 0.639 | 0.61 | 0.939 / 0.923 (10/10/10) | 0.14 | 2.33 | 0.871 / 0.880 |
| recursive-randomhubs | 0.899 ± 0.005 | 0.904 ± 0.003 | 0.919 @ 0.98 | 0.923 | 0.899 ± 0.005 | 6.7 | 11/11/11 | 0.970 ± 0.005 | 0.206 | 0.639 | 0.66 | 0.899 / 0.904 (11/11/11) | 0.29 | 2.60 | 0.909 / 0.899 |
| recursive-e100 | 0.940 ± 0.000 | 0.923 ± 0.000 | 0.950 @ 0.99 | 0.937 | 0.940 ± 0.000 | 7.0 | 10/10/10 | 0.985 ± 0.000 | 0.206 | 0.611 | 0.31 | 0.940 / 0.923 (10/10/10) | 0.38 | 2.22 | 0.868 / 0.878 |

**tms_droplet_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.085 ± 0.017 | 0.628 ± 0.014 | 0.364 @ 0.68 | 0.788 | 0.402 ± 0.031 | 5.7 | 161/147/107 | 0.347 ± 0.037 | 0.089 | 0.771 | 3.75 | 0.318 / 0.652 (11/11/107) | 0.72 | 11.53 | 0.106 / 0.634 |
| recursive | 0.105 ± 0.012 | 0.647 ± 0.011 | 0.384 @ 0.71 | 0.791 | 0.390 ± 0.014 | 6.3 | 107/110/137 | 0.406 ± 0.044 | 0.086 | 0.783 | 3.18 | 0.341 / 0.627 (12/5/14) | 0.83 | 11.41 | 0.097 / 0.620 |
| recursive-r2 | 0.139 ± 0.015 | 0.662 ± 0.005 | 0.441 @ 0.74 | 0.799 | 0.384 ± 0.032 | 5.7 | 96/97/85 | 0.421 ± 0.028 | 0.086 | 0.757 | 3.15 | 0.312 / 0.657 (96/11/12) | 2.68 | 12.14 | 0.077 / 0.591 |
| recursive-r3 | 0.100 ± 0.016 | 0.642 ± 0.014 | 0.379 @ 0.70 | 0.790 | 0.419 ± 0.044 | 6.0 | 138/146/112 | 0.374 ± 0.025 | 0.086 | 0.771 | 3.08 | 0.327 / 0.679 (13/69/17) | 1.20 | 11.11 | 0.099 / 0.631 |
| recursive-sqrt | 0.105 ± 0.016 | 0.646 ± 0.014 | 0.380 @ 0.70 | 0.791 | 0.381 ± 0.007 | 5.7 | 132/137/105 | 0.380 ± 0.052 | 0.088 | 0.777 | 2.89 | 0.308 / 0.668 (13/71/8) | 0.22 | 10.64 | 0.150 / 0.647 |
| recursive-randomhubs | 0.105 ± 0.021 | 0.647 ± 0.018 | 0.382 @ 0.71 | 0.792 | 0.408 ± 0.023 | 6.3 | 151/108/110 | 0.353 ± 0.075 | 0.086 | 0.780 | 3.46 | 0.315 / 0.663 (9/10/110) | 0.77 | 11.70 | 0.096 / 0.626 |
| recursive-e100 | 0.101 ± 0.015 | 0.641 ± 0.013 | 0.396 @ 0.69 | 0.795 | 0.442 ± 0.026 | 7.0 | 110/99/144 | 0.365 ± 0.058 | 0.087 | 0.783 | 1.48 | 0.181 / 0.568 (4/99/4) | 0.83 | 9.39 | 0.097 / 0.620 |

**tms_facs_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s | auto-layer ARI / AMI (clusters) | init s | fit s | init-only ARI / AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.191 ± 0.051 | 0.670 ± 0.027 | 0.602 @ 0.72 | 0.805 | 0.578 ± 0.013 | 5.7 | 125/152/119 | 0.333 ± 0.066 | 0.094 | 0.783 | 1.21 | 0.562 / 0.749 (22/23/23) | 0.38 | 4.34 | 0.137 / 0.614 |
| recursive | 0.210 ± 0.039 | 0.676 ± 0.018 | 0.599 @ 0.72 | 0.806 | 0.607 ± 0.041 | 5.3 | 104/117/141 | 0.366 ± 0.051 | 0.093 | 0.793 | 1.20 | 0.543 / 0.733 (14/49/31) | 0.52 | 4.42 | 0.070 / 0.521 |
| recursive-r2 | 0.233 ± 0.122 | 0.663 ± 0.050 | 0.627 @ 0.70 | 0.807 | 0.630 ± 0.012 | 5.7 | 85/139/173 | 0.408 ± 0.060 | 0.093 | 0.791 | 1.24 | 0.540 / 0.729 (16/11/33) | 1.45 | 4.93 | 0.124 / 0.622 |
| recursive-r3 | 0.178 ± 0.102 | 0.626 ± 0.065 | 0.568 @ 0.64 | 0.797 | 0.584 ± 0.039 | 5.0 | 172/185/104 | 0.368 ± 0.031 | 0.093 | 0.784 | 1.25 | 0.522 / 0.731 (21/30/14) | 0.69 | 4.68 | 0.067 / 0.535 |
| recursive-sqrt | 0.140 ± 0.012 | 0.629 ± 0.004 | 0.587 @ 0.63 | 0.801 | 0.575 ± 0.027 | 4.7 | 158/163/156 | 0.424 ± 0.037 | 0.094 | 0.793 | 1.22 | 0.574 / 0.751 (26/22/29) | 0.16 | 4.11 | 0.073 / 0.563 |
| recursive-randomhubs | 0.173 ± 0.068 | 0.639 ± 0.045 | 0.587 @ 0.65 | 0.800 | 0.585 ± 0.034 | 5.3 | 169/175/105 | 0.380 ± 0.048 | 0.093 | 0.797 | 1.20 | 0.534 / 0.734 (14/21/46) | 0.45 | 4.36 | 0.132 / 0.592 |
| recursive-e100 | 0.153 ± 0.019 | 0.635 ± 0.012 | 0.577 @ 0.64 | 0.801 | 0.584 ± 0.011 | 5.0 | 152/141/154 | 0.388 ± 0.025 | 0.095 | 0.778 | 0.63 | 0.584 / 0.756 (24/29/22) | 0.52 | 3.83 | 0.070 / 0.521 |

</details>
