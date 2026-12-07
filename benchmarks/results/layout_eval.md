# Layout options and EVoC clustering quality

Does UMAP 0.6's layout machinery (Adam, the tanh soft gradient cap that makes
high repulsion usable, hard-negative mining, the radial lookup table) improve
EVoC's clustering, or does it blur the density contrast HDBSCAN relies on?

## New defaults

EVoC now uses a new default layout and a new way of choosing layers:

- **Layout:** Adam with the tanh-capped repulsion at strength 4,
  `adam_alpha=2`, 200 epochs.
- **Layer selection:** `persistence_weighting="uniform"`.

The earlier behaviour is still available and gives bit-identical seeded
output:

```python
EVoC(n_epochs=50, node_embedding_kwds={"optimizer": None, "gradient_cap": "clip",
     "repulsion_strength": 1.0}, persistence_weighting="distance")
```

The grids further down were run with this earlier behaviour as the base
(`--legacy-base`). In them, "default" means that earlier default.

### Why layer selection changed too

On its own, the Adam layout at strength 4 regressed badly on MNIST. ARI of the
layer closest to 10 clusters fell from 0.898 to 0.746 ± 0.175, and on
MNIST-int8 from 0.906 to 0.419. No layer between about 16 and 3 clusters was
returned.

The embedding itself was better. Forcing `approx_n_clusters=10` on the same
embeddings gave ARI 0.939 (MNIST) and 0.940 (MNIST-int8), with seed ARI 0.98,
against 0.898 / 0.906 for the old default.

The cause was in layer selection, in two steps:

1. Layers are peaks of total persistence over minimum cluster sizes. Each
   cluster's lifetime there is weighted by `exp(-d)`, where `d` is the
   embedding distance at which the cluster splits.
2. Peaks are taken by persistence. A peak whose clusters overlap a chosen
   layer's (Jaccard similarity above 0.2) is dropped.

The weight in step 1 depends on the embedding's absolute scale. The
strength-4 layout is about twice as spread out (RMS radius 8.9 against 4.3).
So its coarse splits happen at larger distances and are down-weighted. The
16-cluster peak then outranked the 11-cluster peak (ARI 0.888). Their cluster
sets overlap with Jaccard similarity 0.29, so step 2 dropped the 11-cluster
peak.

Scaling the embedding by 0.25 before clustering brought the 11-cluster layer
back. Scaling the old layout's embedding anywhere from ×0.25 to ×2 changed
nothing. `persistence_weighting="uniform"` drops the distance weight and ranks
peaks by their lifetime in cluster sizes alone, which no rescaling of the
embedding can change.

### Results

The table compares, by dataset and embedding dimension: the old default
("old"), uniform weighting alone ("old+U"), the new layout with the old
weighting ("new layout"), the new default ("new"), and Adam at strength 2
with uniform weighting ("rep2+U"). Each cell is AMI of the layer closest to
the class count (noise as a class), with coverage in brackets; then seed ARI.

| data | old | old+U | new layout | **new** | rep2+U |
|---|---|---|---|---|---|
| MNIST 4-D | 0.895 (0.95) / 0.94 | 0.895 (0.95) / 0.94 | 0.835 (0.89) / 0.63 | **0.914 (0.98) / 0.95** | 0.915 (0.98) / 0.95 |
| MNIST-int8 4-D | 0.900 (0.95) / 0.95 | 0.900 (0.95) / 0.95 | 0.694 (0.74) / 0.37 | **0.903 (0.97) / 0.92** | 0.924 (0.99) / 0.99 |
| Fashion 4-D | 0.566 (0.78) / 0.55 | 0.566 (0.78) / 0.55 | 0.557 (0.86) / 0.65 | **0.572 (0.89) / 0.71** | 0.587 (0.88) / 0.83 |
| TMS FACS 4-D | 0.657 (0.67) / 0.36 | 0.607 (0.59) / 0.41 | 0.680 (0.71) / 0.44 | **0.687 (0.73) / 0.42** | 0.676 (0.72) / 0.38 |
| TMS droplet 4-D | 0.623 (0.66) / 0.45 | 0.619 (0.66) / 0.44 | 0.651 (0.73) / 0.46 | **0.650 (0.72) / 0.39** | 0.630 (0.66) / 0.48 |
| DBpedia 4-D | 0.643 (0.62) / 0.47 | 0.643 (0.62) / 0.47 | 0.683 (0.70) / 0.44 | **0.694 (0.72) / 0.44** | 0.670 (0.68) / 0.41 |
| CIFAR-100 4-D | 0.782 (0.79) / 0.54 | 0.795 (0.81) / 0.57 | 0.799 (0.84) / 0.47 | **0.821 (0.88) / 0.58** | 0.803 (0.84) / 0.51 |
| MNIST 12-D | 0.896 (0.94) / 0.95 | 0.896 (0.94) / 0.95 | 0.722 (0.83) / 0.33 | **0.917 (0.99) / 0.95** | 0.923 (0.99) / 0.99 |
| Fashion 12-D | 0.525 (0.73) / 0.56 | 0.530 (0.72) / 0.62 | 0.575 (0.90) / 0.63 | **0.588 (0.91) / 0.72** | 0.595 (0.88) / 0.85 |
| TMS FACS 12-D | 0.583 (0.55) / 0.40 | 0.599 (0.57) / 0.44 | 0.698 (0.77) / 0.42 | **0.670 (0.72) / 0.33** | 0.600 (0.59) / 0.33 |
| TMS droplet 12-D | 0.593 (0.60) / 0.49 | 0.605 (0.62) / 0.49 | 0.636 (0.69) / 0.41 | **0.628 (0.68) / 0.35** | 0.615 (0.62) / 0.46 |
| DBpedia 12-D | 0.633 (0.61) / 0.49 | 0.633 (0.61) / 0.49 | 0.684 (0.72) / 0.47 | **0.689 (0.72) / 0.41** | 0.677 (0.70) / 0.49 |
| CIFAR-100 12-D | 0.766 (0.76) / 0.55 | 0.791 (0.80) / 0.58 | 0.779 (0.81) / 0.41 | **0.824 (0.88) / 0.60** | 0.806 (0.85) / 0.57 |

ARI of the same layer, old → new default:

- MNIST: 0.898 → 0.922 (4-D), 0.895 → 0.925 (12-D);
- Fashion: 0.356 → 0.397 (4-D), 0.296 → 0.425 (12-D);
- CIFAR-100: 0.193 → 0.394 (4-D), 0.149 → 0.406 (12-D).

How the new default compares with the old one:

- **AMI** is higher on 12 of 13 dataset / dimension pairs and level on
  MNIST-int8 at 4-D. Coverage is higher everywhere.
- **Seed agreement** is the same or higher on the coarse sets, CIFAR-100 and
  TMS FACS 4-D. It is lower on:
  - TMS droplet: 0.39 against 0.45 at 4-D, 0.35 against 0.49 at 12-D;
  - TMS FACS 12-D: 0.33 against 0.40;
  - DBpedia: 0.44 against 0.47 at 4-D, 0.41 against 0.49 at 12-D.

The comparison with the other columns:

- **Uniform weighting with the old layout** is mixed. On TMS FACS 4-D it
  falls from 0.657 to 0.607. Its value comes with the more spread-out layout.
- **Adam at strength 2** is better on the coarse sets but weaker on the
  fine-grained ones (TMS FACS 12-D: 0.600). Strength 4 is the better default
  across both.

### Cost

Whole `evoc_clusters` fit (`fit_stage_bench.py`, 3 seeds, 12 threads):

| data | old: layout / total (s) | new: layout / total (s) |
|---|---|---|
| MNIST (70k × 784) | 0.42 / 2.76 | 0.77 / 3.00 |
| Fashion (70k × 784) | 0.44 / 2.51 | 0.79 / 2.80 |
| TMS FACS (111k × 512) | 0.69 / 4.07 | 1.23 / 4.29 |
| DBpedia (338k × 384) | 1.93 / 12.73 | 3.75 / 14.57 |

200 Adam epochs cost about 1.8× the old 50 momentum epochs. That adds 5-15%
to a whole fit, where the k-NN graph and the clustering dominate.

The Adam layout is deterministic for a given `random_state` with any number of
threads. So the layout no longer needs `reproducible_flag`. The clustering
step still follows `random_state` as before.

### Predict and update

`predict` (vote, the default method) is unaffected by the layout options.
`embed()` / `predict(method="embedding")` and `update` place new points by
refining their positions under the fit's repulsion strength and gradient cap.

The first version of this refinement took Adam steps after an Adam fit. That
overshot over 10 epochs and left new points outside the clusters of the finer
layers: on MNIST layer 0, 0.87 of new points were noise against 0.76 for
votes. Refinement now takes SGD steps on the fit's kernel. In a comparison of
Adam (three step sizes), SGD and the old refinement, SGD gave noise rates
matching votes and the training data, and the best agreement with votes on
every layer.

`predict_update_bench.py`: fit on the 60k training rows, then predict or add
the 10k test rows. Seeds 0-1.

| | old default | new default |
|---|---|---|
| MNIST `labels_` layer (10 clusters): vote vs refit / vs truth | 0.920 / 0.899 | 0.961 / 0.924 |
| MNIST `labels_` layer: embedding vs refit / vs truth | 0.923 / 0.896 | 0.950 / 0.915 |
| MNIST layer 0: embedding vs refit, predicted noise (train noise) | 0.149, 0.78 (0.73) | 0.145, 0.72 (0.72) |
| Fashion `labels_` layer: vote / embedding vs refit | 0.466 / 0.472 (7 clusters) | 0.552 / 0.553 (12 clusters) |
| MNIST update 10k (`optimize="new"`): stability / agreement with refit | 0.982 / 0.934 | 0.998 / 0.976 |
| Fashion update 10k (`optimize="new"`): stability / agreement with refit | 0.641 / 0.604 | 0.749 / 0.657 |
| MNIST update 10k (`optimize="all"`): stability / drift | 0.974 / 0.98 | 0.997 / 3.87 |

Two things change with `optimize="all"`:

- **Drift is larger.** Drift is measured in median embedding nearest-neighbour
  distances. Existing points now move about 4 of these, against 1 before, even
  though their labels are more stable.
- **The learning rate is relative.** The rerun Adam layout scales its learning
  rate by `initial_alpha / 0.1`, so `initial_alpha` means the same as before
  relative to the fit.


## Summary of the option grids

The evaluation has two parts. The first used MNIST and Fashion-MNIST, which
have 10 classes of about 7,000 points each. The second used four larger sets
with many fine-grained classes:

- Tabula Muris Senis FACS (110,824 cells, 120 cell types) and droplet
  (245,389 cells, 123 cell types), each as a 512-D PCA;
- DBpedia level-3 classes (337,739 abstracts, 219 classes, MiniLM-L6
  embeddings);
- CIFAR-100 (60,000 images, 100 classes, 1280-D embeddings).

The conclusions differ between the coarse and the fine-grained data.

1. **Repulsion strength.** On the coarse sets, raising it hurts: clusters
   split and seeds disagree. On the fine-grained sets, moderate to high
   strength (4-8, with either cap) raises AMI on all four sets, by
   +0.01-0.08. Most of that gain comes from coverage: fewer points are left
   as noise (DBpedia 0.62 → 0.70-0.79, droplet 0.66 → 0.74), while AMI on
   the clustered points alone drops a little (DBpedia 0.88 → 0.84-0.87,
   droplet 0.80 → 0.78-0.79). So higher repulsion mainly moves the boundary
   between noise and clusters. Seed agreement is about the same as the
   default, or lower at the highest strengths.
2. **Epoch budget.** 50 epochs is short for the fine-grained sets. The best
   result on each one used 100-200 epochs.
3. **Adam.** It is not better per epoch: at 50 epochs and low strength it
   leaves more points as noise (lower coverage, higher clustered-only AMI).
   But it costs about half as much per epoch, so 200 Adam epochs take about
   as long as 100 momentum epochs.
   - On Tabula Muris Senis FACS, Adam + tanh at strength 2 with `adam_alpha=2`
     and 100-200 epochs was the best and most stable config (AMI 0.73 vs
     0.66, seed ARI 0.61 vs 0.36).
   - On DBpedia, Adam + tanh at strength 8 with 200 epochs was best (AMI
     0.721 vs 0.643, seed ARI unchanged).
4. **Hard negatives do not help.** A window of n/16 hurts on every set
   (AMI down 0.02-0.10, coverage and seed agreement down). n/4 is neutral at
   best. They raise k-NN preservation, i.e. they improve local neighbourhoods
   at the expense of cluster-level density contrast. Excluding graph
   neighbours makes little difference. They also add 30-100% to layout time.
5. **No single config beats the default on every set.** The most consistent
   improvements over the default are:
   - momentum + clip, strength 4, 100 epochs (`repulsion_strength=4,
     n_epochs=100`): AMI +0.009 / +0.028 / +0.057 / +0.008 on FACS / droplet
     / DBpedia / CIFAR-100, with seed agreement at or above the default except
     on CIFAR-100. It costs 2x the default's layout time.
   - Adam + tanh, strength 4, `adam_alpha=2`, 200 epochs: AMI +0.023 / +0.028
     / +0.040 / +0.017, at about the same layout time as the previous config.
   - Momentum + clip at strength 8 and 50 epochs: +0.029 / +0.033 / +0.033 /
     +0.009 at no extra cost, but with lower seed agreement on the droplet
     set.

   On MNIST, strengths of 4-8 cost 0.05-0.25 ARI, so any change to the
   default strength is a trade-off between coarse and fine-grained data.

**Recommendation:** keep the current defaults in this PR. The fine-grained
results argue for two follow-ups:

- consider a larger default `repulsion_strength` (about 4) together with more
  epochs (or Adam, which makes the extra epochs cheaper), after checking how
  much of the gain is coverage that `min_samples` / `base_min_cluster_size`
  could also deliver;
- do not adopt hard-negative mining for EVoC.

The tanh cap is not clearly better than clipping on the fine-grained sets. On
the coarse sets it gave denser, more stable clusters at 4 dimensions. The
lookup table speeds up tanh layouts by 15-30% single-threaded.

## Fine-grained datasets

Same pipeline as below: `evoc_clusters` defaults with `n_neighbors=15`, so a
4-D embedding. Seeds 0-2. Grids `--legacy-base --stage fine fine-epochs` in
`benchmarks/layout_quality_eval.py`; the sets are built by
`benchmarks/make_finegrained_sets.py` (see `benchmarks/README.md`). With
100-200 classes the layer closest to the class count jumps between about 80
and 330 clusters across seeds. Its ARI with noise as its own class is
therefore noisy, and it is very low on DBpedia, where a third of the points
are noise. AMI with noise as a class, together with coverage, is the main
measure here. The full tables also give clustered-only ARI and AMI and the
best layer's ARI.

AMI (noise as a class) of the layer closest to the class count, with its
coverage, and ARI between seeds (mean over 3 seeds):

| config | TMS FACS AMI (cov) | TMS FACS seed ARI | TMS droplet AMI (cov) | TMS droplet seed ARI | DBpedia AMI (cov) | DBpedia seed ARI | CIFAR-100 AMI (cov) | CIFAR-100 seed ARI |
|---|---|---|---|---|---|---|---|---|
| default | 0.657 (0.67) | 0.36 | 0.623 (0.66) | 0.45 | 0.643 (0.62) | 0.47 | 0.782 (0.79) | 0.54 |
| default-e100 | 0.695 (0.76) | 0.52 | 0.630 (0.67) | 0.48 | 0.645 (0.63) | 0.47 | 0.788 (0.80) | 0.58 |
| default-e200 | 0.660 (0.71) | 0.53 | 0.635 (0.68) | 0.49 | 0.648 (0.63) | 0.48 | 0.784 (0.79) | 0.61 |
| momentum-clip-rep4 | 0.670 (0.72) | 0.38 | 0.638 (0.70) | 0.43 | 0.676 (0.68) | 0.44 | 0.784 (0.80) | 0.50 |
| momentum-clip-rep8 | 0.686 (0.72) | 0.43 | 0.656 (0.75) | 0.36 | 0.676 (0.69) | 0.45 | 0.791 (0.82) | 0.52 |
| momentum-clip-rep4-e100 | 0.666 (0.71) | 0.42 | 0.651 (0.74) | 0.56 | 0.700 (0.73) | 0.48 | 0.790 (0.82) | 0.57 |
| momentum-tanh-rep1 | 0.679 (0.71) | 0.39 | 0.633 (0.66) | 0.41 | 0.629 (0.59) | 0.51 | 0.773 (0.76) | 0.59 |
| momentum-tanh-rep4 | 0.593 (0.60) | 0.36 | 0.629 (0.68) | 0.48 | 0.667 (0.67) | 0.46 | 0.792 (0.81) | 0.56 |
| momentum-tanh-rep8 | 0.645 (0.69) | 0.37 | 0.634 (0.70) | 0.45 | 0.682 (0.70) | 0.44 | 0.790 (0.81) | 0.55 |
| momentum-tanh-rep8-e100 | 0.630 (0.67) | 0.39 | 0.645 (0.74) | 0.48 | 0.707 (0.76) | 0.48 | 0.775 (0.81) | 0.39 |
| adam-tanh-rep1 | 0.630 (0.60) | 0.27 | 0.605 (0.59) | 0.40 | 0.603 (0.56) | 0.43 | 0.782 (0.80) | 0.46 |
| adam-tanh-rep2-adam_alpha2 | 0.671 (0.69) | 0.37 | 0.613 (0.60) | 0.42 | 0.638 (0.62) | 0.38 | 0.779 (0.80) | 0.46 |
| adam-tanh-rep8-adam_alpha2 | 0.681 (0.71) | 0.46 | 0.639 (0.69) | 0.36 | 0.645 (0.64) | 0.34 | 0.785 (0.80) | 0.46 |
| adam-tanh-rep2-adam_alpha2-e100 | 0.727 (0.82) | 0.61 | 0.623 (0.65) | 0.49 | 0.648 (0.63) | 0.45 | 0.788 (0.81) | 0.45 |
| adam-tanh-rep2-adam_alpha2-e200 | 0.734 (0.83) | 0.61 | 0.622 (0.65) | 0.48 | 0.649 (0.63) | 0.46 | 0.780 (0.80) | 0.49 |
| adam-tanh-rep4-adam_alpha2-e200 | 0.680 (0.71) | 0.44 | 0.651 (0.73) | 0.46 | 0.683 (0.70) | 0.44 | 0.799 (0.84) | 0.47 |
| adam-tanh-rep8-adam_alpha2-e200 | 0.650 (0.70) | 0.33 | 0.646 (0.74) | 0.44 | 0.721 (0.79) | 0.47 | 0.776 (0.82) | 0.41 |
| momentum-tanh-rep1-hn4 | 0.643 (0.66) | 0.41 | 0.626 (0.66) | 0.52 | 0.649 (0.63) | 0.50 | 0.783 (0.78) | 0.60 |
| momentum-tanh-rep1-hn16 | 0.598 (0.60) | 0.43 | 0.580 (0.59) | 0.47 | 0.615 (0.58) | 0.49 | 0.764 (0.75) | 0.58 |
| adam-tanh-rep1-adam_alpha2-hn4 | 0.595 (0.55) | 0.42 | 0.617 (0.63) | 0.42 | 0.643 (0.62) | 0.50 | 0.792 (0.80) | 0.57 |
| adam-tanh-rep1-adam_alpha2-hn16 | 0.568 (0.52) | 0.35 | 0.590 (0.59) | 0.36 | 0.609 (0.57) | 0.44 | 0.764 (0.75) | 0.50 |
| adam-tanh-rep4-adam_alpha2-hn4 | 0.646 (0.66) | 0.39 | 0.611 (0.65) | 0.40 | 0.661 (0.66) | 0.43 | 0.790 (0.81) | 0.49 |
| adam-tanh-rep4-adam_alpha2-hn16 | 0.559 (0.54) | 0.28 | 0.562 (0.55) | 0.33 | 0.620 (0.60) | 0.37 | 0.759 (0.76) | 0.43 |

<details><summary>tms_facs: all configs</summary>

**tms_facs_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.227 ± 0.098 | 0.657 ± 0.031 | 0.667 @ 0.67 | 0.822 | 0.485 ± 0.048 | 6.0 | 119/76/118 | 0.360 ± 0.132 | 0.089 | 0.734 | 0.88 |
| momentum-clip-rep2 | 0.142 ± 0.053 | 0.612 ± 0.037 | 0.523 @ 0.61 | 0.795 | 0.510 ± 0.024 | 5.3 | 108/173/178 | 0.373 ± 0.062 | 0.088 | 0.720 | 0.80 |
| momentum-clip-rep4 | 0.251 ± 0.139 | 0.670 ± 0.038 | 0.649 @ 0.72 | 0.813 | 0.483 ± 0.034 | 5.0 | 75/120/128 | 0.379 ± 0.117 | 0.087 | 0.732 | 0.83 |
| momentum-clip-rep8 | 0.258 ± 0.033 | 0.686 ± 0.013 | 0.575 @ 0.72 | 0.806 | 0.567 ± 0.050 | 5.7 | 97/114/98 | 0.434 ± 0.041 | 0.084 | 0.768 | 1.33 |
| momentum-tanh-rep0.5 | 0.144 ± 0.045 | 0.613 ± 0.041 | 0.669 @ 0.58 | 0.824 | 0.507 ± 0.043 | 5.3 | 175/171/122 | 0.304 ± 0.055 | 0.076 | 0.713 | 1.08 |
| momentum-tanh-rep1 | 0.293 ± 0.083 | 0.679 ± 0.027 | 0.759 @ 0.71 | 0.835 | 0.502 ± 0.027 | 5.3 | 128/94/100 | 0.386 ± 0.109 | 0.078 | 0.777 | 0.91 |
| momentum-tanh-rep2 | 0.288 ± 0.146 | 0.657 ± 0.075 | 0.726 @ 0.68 | 0.827 | 0.541 ± 0.032 | 5.0 | 81/95/179 | 0.518 ± 0.065 | 0.081 | 0.761 | 1.19 |
| momentum-tanh-rep4 | 0.114 ± 0.017 | 0.593 ± 0.022 | 0.550 @ 0.60 | 0.792 | 0.557 ± 0.018 | 5.3 | 147/172/164 | 0.357 ± 0.077 | 0.085 | 0.700 | 1.23 |
| momentum-tanh-rep8 | 0.180 ± 0.079 | 0.645 ± 0.050 | 0.600 @ 0.69 | 0.803 | 0.454 ± 0.022 | 5.3 | 103/183/86 | 0.367 ± 0.034 | 0.091 | 0.710 | 1.04 |
| momentum-tanh-rep16 | 0.109 ± 0.019 | 0.609 ± 0.014 | 0.456 @ 0.62 | 0.788 | 0.430 ± 0.024 | 5.3 | 124/165/120 | 0.402 ± 0.029 | 0.102 | 0.728 | 1.19 |
| adam-tanh-rep0.5 | 0.341 ± 0.061 | 0.699 ± 0.018 | 0.851 @ 0.74 | 0.854 | 0.507 ± 0.009 | 5.3 | 84/102/87 | 0.446 ± 0.045 | 0.066 | 0.790 | 0.51 |
| adam-tanh-rep1 | 0.183 ± 0.083 | 0.630 ± 0.046 | 0.708 @ 0.60 | 0.831 | 0.497 ± 0.016 | 4.3 | 141/98/130 | 0.271 ± 0.042 | 0.069 | 0.750 | 0.50 |
| adam-tanh-rep2 | 0.208 ± 0.097 | 0.634 ± 0.061 | 0.697 @ 0.63 | 0.824 | 0.497 ± 0.060 | 5.0 | 102/107/184 | 0.350 ± 0.043 | 0.074 | 0.730 | 0.52 |
| adam-tanh-rep4 | 0.260 ± 0.116 | 0.676 ± 0.030 | 0.745 @ 0.70 | 0.833 | 0.512 ± 0.028 | 4.7 | 83/118/97 | 0.307 ± 0.013 | 0.078 | 0.731 | 0.48 |
| adam-tanh-rep8 | 0.215 ± 0.124 | 0.640 ± 0.061 | 0.675 @ 0.65 | 0.819 | 0.462 ± 0.061 | 4.3 | 168/77/131 | 0.328 ± 0.099 | 0.081 | 0.708 | 0.41 |
| adam-tanh-rep16 | 0.240 ± 0.109 | 0.659 ± 0.050 | 0.754 @ 0.68 | 0.832 | 0.388 ± 0.060 | 5.3 | 138/96/86 | 0.301 ± 0.057 | 0.083 | 0.691 | 0.50 |
| adam-tanh-rep1-adam_alpha2 | 0.187 ± 0.020 | 0.645 ± 0.012 | 0.671 @ 0.61 | 0.829 | 0.528 ± 0.003 | 4.7 | 113/112/110 | 0.468 ± 0.013 | 0.063 | 0.759 | 0.42 |
| adam-tanh-rep2-adam_alpha2 | 0.259 ± 0.051 | 0.671 ± 0.017 | 0.771 @ 0.69 | 0.835 | 0.517 ± 0.012 | 4.0 | 109/118/115 | 0.372 ± 0.059 | 0.068 | 0.760 | 0.51 |
| adam-tanh-rep4-adam_alpha2 | 0.343 ± 0.184 | 0.672 ± 0.082 | 0.751 @ 0.70 | 0.825 | 0.535 ± 0.029 | 5.0 | 182/90/77 | 0.499 ± 0.064 | 0.074 | 0.753 | 0.42 |
| adam-tanh-rep8-adam_alpha2 | 0.251 ± 0.015 | 0.681 ± 0.006 | 0.606 @ 0.71 | 0.813 | 0.463 ± 0.013 | 5.3 | 101/111/101 | 0.464 ± 0.007 | 0.081 | 0.736 | 0.46 |
| adam-tanh-rep1-adam_alpha2-hn16 | 0.096 ± 0.021 | 0.568 ± 0.028 | 0.521 @ 0.52 | 0.803 | 0.471 ± 0.068 | 5.3 | 102/157/121 | 0.349 ± 0.078 | 0.102 | 0.641 | 0.90 |
| adam-tanh-rep1-adam_alpha2-hn16-excl | 0.134 ± 0.088 | 0.581 ± 0.062 | 0.612 @ 0.55 | 0.809 | 0.474 ± 0.044 | 5.3 | 91/177/161 | 0.426 ± 0.005 | 0.103 | 0.655 | 0.84 |
| adam-tanh-rep1-adam_alpha2-hn4 | 0.112 ± 0.021 | 0.595 ± 0.024 | 0.595 @ 0.55 | 0.808 | 0.498 ± 0.036 | 4.7 | 185/129/180 | 0.416 ± 0.025 | 0.087 | 0.714 | 0.82 |
| adam-tanh-rep1-adam_alpha2-hn4-excl | 0.136 ± 0.021 | 0.619 ± 0.016 | 0.597 @ 0.59 | 0.813 | 0.470 ± 0.039 | 5.3 | 148/129/123 | 0.419 ± 0.032 | 0.087 | 0.704 | 0.82 |
| adam-tanh-rep4-adam_alpha2-hn16 | 0.076 ± 0.035 | 0.559 ± 0.052 | 0.553 @ 0.54 | 0.801 | 0.265 ± 0.023 | 5.7 | 90/128/179 | 0.284 ± 0.031 | 0.110 | 0.581 | 0.75 |
| adam-tanh-rep4-adam_alpha2-hn16-excl | 0.110 ± 0.025 | 0.595 ± 0.036 | 0.638 @ 0.59 | 0.812 | 0.386 ± 0.045 | 5.0 | 86/133/103 | 0.276 ± 0.024 | 0.112 | 0.576 | 0.80 |
| adam-tanh-rep4-adam_alpha2-hn4 | 0.154 ± 0.011 | 0.646 ± 0.002 | 0.573 @ 0.66 | 0.806 | 0.334 ± 0.022 | 5.3 | 106/101/97 | 0.389 ± 0.022 | 0.102 | 0.666 | 0.73 |
| adam-tanh-rep4-adam_alpha2-hn4-excl | 0.085 ± 0.020 | 0.592 ± 0.024 | 0.484 @ 0.60 | 0.790 | 0.334 ± 0.022 | 5.3 | 160/177/111 | 0.347 ± 0.030 | 0.103 | 0.675 | 0.79 |
| momentum-tanh-rep1-hn16 | 0.148 ± 0.120 | 0.598 ± 0.063 | 0.618 @ 0.60 | 0.810 | 0.467 ± 0.026 | 6.0 | 155/87/176 | 0.434 ± 0.033 | 0.114 | 0.638 | 1.72 |
| momentum-tanh-rep1-hn4 | 0.191 ± 0.104 | 0.643 ± 0.038 | 0.693 @ 0.66 | 0.824 | 0.496 ± 0.063 | 6.3 | 131/130/82 | 0.415 ± 0.046 | 0.098 | 0.696 | 1.30 |
| default-e100 | 0.358 ± 0.068 | 0.695 ± 0.020 | 0.829 @ 0.76 | 0.833 | 0.495 ± 0.007 | 5.7 | 84/82/82 | 0.523 ± 0.016 | 0.097 | 0.737 | 1.98 |
| momentum-tanh-rep1-e100 | 0.311 ± 0.156 | 0.667 ± 0.071 | 0.725 @ 0.70 | 0.825 | 0.560 ± 0.024 | 5.3 | 80/87/182 | 0.572 ± 0.064 | 0.087 | 0.768 | 2.20 |
| adam-tanh-rep2-adam_alpha2-e100 | 0.475 ± 0.017 | 0.727 ± 0.004 | 0.811 @ 0.82 | 0.833 | 0.586 ± 0.019 | 5.0 | 95/82/90 | 0.611 ± 0.015 | 0.076 | 0.787 | 0.80 |
| adam-tanh-rep8-adam_alpha2-e100 | 0.130 ± 0.041 | 0.626 ± 0.031 | 0.481 @ 0.66 | 0.784 | 0.516 ± 0.051 | 5.0 | 128/160/130 | 0.331 ± 0.046 | 0.089 | 0.763 | 0.80 |
| default-e200 | 0.277 ± 0.127 | 0.660 ± 0.050 | 0.691 @ 0.71 | 0.812 | 0.514 ± 0.053 | 5.7 | 91/92/171 | 0.532 ± 0.035 | 0.100 | 0.729 | 3.72 |
| momentum-clip-rep4-e100 | 0.271 ± 0.157 | 0.666 ± 0.052 | 0.596 @ 0.71 | 0.801 | 0.568 ± 0.065 | 6.0 | 96/84/166 | 0.418 ± 0.094 | 0.092 | 0.750 | 1.59 |
| momentum-tanh-rep2-e100 | 0.349 ± 0.165 | 0.684 ± 0.061 | 0.730 @ 0.73 | 0.824 | 0.580 ± 0.026 | 5.7 | 82/171/92 | 0.587 ± 0.086 | 0.090 | 0.781 | 1.99 |
| adam-tanh-rep2-e100 | 0.437 ± 0.025 | 0.719 ± 0.007 | 0.817 @ 0.80 | 0.834 | 0.585 ± 0.038 | 5.7 | 103/92/88 | 0.570 ± 0.019 | 0.083 | 0.788 | 0.83 |
| adam-tanh-rep1-adam_alpha2-e100 | 0.266 ± 0.100 | 0.663 ± 0.046 | 0.741 @ 0.69 | 0.827 | 0.533 ± 0.057 | 5.0 | 168/96/126 | 0.360 ± 0.105 | 0.074 | 0.770 | 1.04 |
| adam-tanh-rep4-adam_alpha2-e100 | 0.194 ± 0.118 | 0.633 ± 0.057 | 0.547 @ 0.64 | 0.797 | 0.603 ± 0.044 | 4.7 | 159/165/94 | 0.403 ± 0.033 | 0.081 | 0.752 | 0.85 |
| adam-tanh-rep2-adam_alpha2-e200 | 0.497 ± 0.007 | 0.734 ± 0.001 | 0.809 @ 0.83 | 0.832 | 0.610 ± 0.024 | 5.7 | 94/85/78 | 0.608 ± 0.014 | 0.075 | 0.803 | 1.75 |
| adam-tanh-rep4-adam_alpha2-e200 | 0.276 ± 0.093 | 0.680 ± 0.042 | 0.564 @ 0.71 | 0.797 | 0.616 ± 0.022 | 4.3 | 104/168/97 | 0.443 ± 0.048 | 0.081 | 0.781 | 1.83 |
| adam-tanh-rep2-adam_alpha2-hn4-e100 | 0.079 ± 0.004 | 0.579 ± 0.007 | 0.450 @ 0.57 | 0.786 | 0.505 ± 0.050 | 5.7 | 178/145/148 | 0.442 ± 0.016 | 0.100 | 0.706 | 1.63 |
| momentum-tanh-rep8-e100 | 0.121 ± 0.026 | 0.630 ± 0.017 | 0.479 @ 0.67 | 0.786 | 0.486 ± 0.015 | 5.3 | 108/171/119 | 0.392 ± 0.051 | 0.100 | 0.741 | 2.37 |
| adam-tanh-rep8-adam_alpha2-e200 | 0.147 ± 0.020 | 0.650 ± 0.016 | 0.470 @ 0.70 | 0.783 | 0.548 ± 0.027 | 5.3 | 130/145/116 | 0.332 ± 0.027 | 0.089 | 0.772 | 1.75 |

</details>

<details><summary>tms_droplet: all configs</summary>

**tms_droplet_pca512_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.078 ± 0.003 | 0.623 ± 0.000 | 0.397 @ 0.66 | 0.801 | 0.301 ± 0.016 | 7.0 | 133/102/128 | 0.446 ± 0.018 | 0.095 | 0.685 | 1.23 |
| momentum-clip-rep2 | 0.077 ± 0.007 | 0.622 ± 0.008 | 0.376 @ 0.67 | 0.795 | 0.281 ± 0.016 | 6.3 | 132/138/127 | 0.462 ± 0.018 | 0.093 | 0.695 | 1.32 |
| momentum-clip-rep4 | 0.088 ± 0.007 | 0.638 ± 0.005 | 0.373 @ 0.70 | 0.794 | 0.292 ± 0.034 | 7.0 | 134/129/97 | 0.429 ± 0.021 | 0.090 | 0.703 | 1.22 |
| momentum-clip-rep8 | 0.121 ± 0.033 | 0.656 ± 0.015 | 0.384 @ 0.75 | 0.790 | 0.236 ± 0.004 | 6.0 | 138/110/84 | 0.363 ± 0.036 | 0.087 | 0.707 | 1.48 |
| momentum-tanh-rep0.5 | 0.079 ± 0.008 | 0.605 ± 0.012 | 0.474 @ 0.60 | 0.815 | 0.310 ± 0.062 | 6.3 | 150/125/138 | 0.401 ± 0.010 | 0.079 | 0.680 | 1.58 |
| momentum-tanh-rep1 | 0.102 ± 0.026 | 0.633 ± 0.015 | 0.453 @ 0.66 | 0.812 | 0.333 ± 0.018 | 6.3 | 134/119/94 | 0.407 ± 0.071 | 0.079 | 0.707 | 1.50 |
| momentum-tanh-rep2 | 0.075 ± 0.005 | 0.613 ± 0.007 | 0.388 @ 0.64 | 0.799 | 0.310 ± 0.017 | 6.0 | 132/149/150 | 0.453 ± 0.003 | 0.083 | 0.703 | 1.40 |
| momentum-tanh-rep4 | 0.080 ± 0.004 | 0.629 ± 0.006 | 0.370 @ 0.68 | 0.793 | 0.273 ± 0.026 | 6.3 | 139/131/125 | 0.477 ± 0.007 | 0.088 | 0.711 | 1.43 |
| momentum-tanh-rep8 | 0.080 ± 0.003 | 0.634 ± 0.001 | 0.344 @ 0.70 | 0.788 | 0.220 ± 0.023 | 5.7 | 127/133/130 | 0.450 ± 0.012 | 0.093 | 0.706 | 1.42 |
| momentum-tanh-rep16 | 0.089 ± 0.014 | 0.632 ± 0.014 | 0.349 @ 0.70 | 0.785 | 0.168 ± 0.025 | 5.0 | 161/108/114 | 0.371 ± 0.060 | 0.104 | 0.681 | 1.56 |
| adam-tanh-rep0.5 | 0.077 ± 0.010 | 0.599 ± 0.009 | 0.563 @ 0.56 | 0.827 | 0.399 ± 0.019 | 6.0 | 165/142/142 | 0.406 ± 0.026 | 0.058 | 0.735 | 0.73 |
| adam-tanh-rep1 | 0.079 ± 0.013 | 0.605 ± 0.019 | 0.480 @ 0.59 | 0.819 | 0.321 ± 0.028 | 6.3 | 152/120/134 | 0.400 ± 0.033 | 0.062 | 0.726 | 0.74 |
| adam-tanh-rep2 | 0.074 ± 0.007 | 0.606 ± 0.010 | 0.452 @ 0.59 | 0.814 | 0.329 ± 0.018 | 5.7 | 161/128/139 | 0.415 ± 0.022 | 0.066 | 0.725 | 0.70 |
| adam-tanh-rep4 | 0.080 ± 0.024 | 0.616 ± 0.019 | 0.447 @ 0.64 | 0.808 | 0.285 ± 0.025 | 5.7 | 100/139/139 | 0.354 ± 0.030 | 0.069 | 0.713 | 0.70 |
| adam-tanh-rep8 | 0.089 ± 0.007 | 0.629 ± 0.007 | 0.442 @ 0.66 | 0.807 | 0.241 ± 0.016 | 5.7 | 107/110/103 | 0.403 ± 0.016 | 0.072 | 0.714 | 0.75 |
| adam-tanh-rep16 | 0.097 ± 0.006 | 0.631 ± 0.004 | 0.481 @ 0.65 | 0.814 | 0.208 ± 0.022 | 5.7 | 107/112/90 | 0.357 ± 0.012 | 0.076 | 0.708 | 0.72 |
| adam-tanh-rep1-adam_alpha2 | 0.085 ± 0.011 | 0.605 ± 0.009 | 0.584 @ 0.59 | 0.825 | 0.328 ± 0.029 | 5.7 | 153/146/135 | 0.376 ± 0.019 | 0.054 | 0.733 | 0.72 |
| adam-tanh-rep2-adam_alpha2 | 0.079 ± 0.002 | 0.613 ± 0.001 | 0.488 @ 0.60 | 0.819 | 0.336 ± 0.016 | 6.0 | 159/129/137 | 0.422 ± 0.005 | 0.061 | 0.744 | 0.79 |
| adam-tanh-rep4-adam_alpha2 | 0.060 ± 0.004 | 0.593 ± 0.006 | 0.403 @ 0.60 | 0.799 | 0.288 ± 0.017 | 5.7 | 167/153/137 | 0.378 ± 0.007 | 0.067 | 0.718 | 0.70 |
| adam-tanh-rep8-adam_alpha2 | 0.096 ± 0.002 | 0.639 ± 0.004 | 0.421 @ 0.69 | 0.801 | 0.242 ± 0.032 | 5.3 | 121/100/114 | 0.363 ± 0.003 | 0.074 | 0.720 | 0.62 |
| adam-tanh-rep1-adam_alpha2-hn16 | 0.068 ± 0.017 | 0.590 ± 0.021 | 0.436 @ 0.59 | 0.807 | 0.299 ± 0.007 | 6.3 | 122/150/88 | 0.364 ± 0.025 | 0.101 | 0.604 | 1.15 |
| adam-tanh-rep1-adam_alpha2-hn16-excl | 0.071 ± 0.005 | 0.598 ± 0.007 | 0.436 @ 0.61 | 0.806 | 0.307 ± 0.011 | 6.7 | 100/112/121 | 0.386 ± 0.024 | 0.102 | 0.591 | 1.37 |
| adam-tanh-rep1-adam_alpha2-hn4 | 0.077 ± 0.014 | 0.617 ± 0.016 | 0.421 @ 0.63 | 0.806 | 0.322 ± 0.025 | 6.7 | 100/128/161 | 0.419 ± 0.019 | 0.079 | 0.708 | 1.18 |
| adam-tanh-rep1-adam_alpha2-hn4-excl | 0.116 ± 0.013 | 0.645 ± 0.007 | 0.470 @ 0.69 | 0.808 | 0.304 ± 0.009 | 6.3 | 103/102/86 | 0.435 ± 0.012 | 0.079 | 0.692 | 1.30 |
| adam-tanh-rep4-adam_alpha2-hn16 | 0.054 ± 0.010 | 0.562 ± 0.022 | 0.372 @ 0.55 | 0.797 | 0.302 ± 0.005 | 6.7 | 174/125/129 | 0.331 ± 0.036 | 0.113 | 0.532 | 1.26 |
| adam-tanh-rep4-adam_alpha2-hn16-excl | 0.064 ± 0.002 | 0.589 ± 0.005 | 0.409 @ 0.60 | 0.800 | 0.263 ± 0.038 | 6.7 | 110/111/126 | 0.365 ± 0.012 | 0.114 | 0.508 | 1.37 |
| adam-tanh-rep4-adam_alpha2-hn4 | 0.067 ± 0.007 | 0.611 ± 0.006 | 0.352 @ 0.65 | 0.788 | 0.255 ± 0.053 | 6.3 | 150/138/134 | 0.404 ± 0.007 | 0.098 | 0.646 | 1.14 |
| adam-tanh-rep4-adam_alpha2-hn4-excl | 0.070 ± 0.007 | 0.611 ± 0.008 | 0.363 @ 0.65 | 0.790 | 0.298 ± 0.019 | 6.7 | 142/132/130 | 0.392 ± 0.020 | 0.098 | 0.644 | 1.28 |
| momentum-tanh-rep1-hn16 | 0.061 ± 0.018 | 0.580 ± 0.030 | 0.372 @ 0.59 | 0.794 | 0.323 ± 0.025 | 6.7 | 94/169/176 | 0.472 ± 0.023 | 0.126 | 0.581 | 2.10 |
| momentum-tanh-rep1-hn4 | 0.081 ± 0.005 | 0.626 ± 0.006 | 0.385 @ 0.66 | 0.798 | 0.303 ± 0.015 | 6.7 | 128/140/121 | 0.518 ± 0.030 | 0.102 | 0.692 | 2.14 |
| momentum-tanh-rep1-e100 | 0.081 ± 0.014 | 0.618 ± 0.016 | 0.394 @ 0.64 | 0.800 | 0.343 ± 0.007 | 6.3 | 165/132/133 | 0.504 ± 0.026 | 0.089 | 0.701 | 3.00 |
| adam-tanh-rep8-adam_alpha2-e100 | 0.091 ± 0.025 | 0.639 ± 0.020 | 0.322 @ 0.73 | 0.776 | 0.242 ± 0.058 | 6.0 | 170/112/166 | 0.362 ± 0.025 | 0.086 | 0.717 | 1.39 |
| default-e200 | 0.090 ± 0.008 | 0.635 ± 0.005 | 0.391 @ 0.68 | 0.798 | 0.166 ± 0.041 | 5.3 | 123/129/88 | 0.490 ± 0.075 | 0.104 | 0.706 | 5.03 |
| momentum-clip-rep4-e100 | 0.102 ± 0.002 | 0.651 ± 0.001 | 0.349 @ 0.74 | 0.785 | 0.253 ± 0.057 | 6.3 | 125/126/128 | 0.555 ± 0.019 | 0.097 | 0.728 | 2.76 |
| momentum-tanh-rep2-e100 | 0.082 ± 0.005 | 0.626 ± 0.006 | 0.371 @ 0.67 | 0.793 | 0.341 ± 0.025 | 6.0 | 150/133/147 | 0.526 ± 0.009 | 0.092 | 0.714 | 3.27 |
| adam-tanh-rep2-e100 | 0.091 ± 0.012 | 0.626 ± 0.014 | 0.403 @ 0.66 | 0.798 | 0.361 ± 0.015 | 6.3 | 135/125/146 | 0.465 ± 0.021 | 0.081 | 0.724 | 1.36 |
| adam-tanh-rep1-adam_alpha2-e100 | 0.083 ± 0.005 | 0.614 ± 0.006 | 0.433 @ 0.62 | 0.805 | 0.353 ± 0.018 | 6.0 | 125/125/145 | 0.450 ± 0.019 | 0.071 | 0.732 | 1.48 |
| adam-tanh-rep4-adam_alpha2-e100 | 0.112 ± 0.033 | 0.647 ± 0.017 | 0.385 @ 0.72 | 0.790 | 0.286 ± 0.042 | 6.0 | 129/104/145 | 0.368 ± 0.055 | 0.080 | 0.730 | 1.43 |
| adam-tanh-rep2-adam_alpha2-e200 | 0.084 ± 0.006 | 0.622 ± 0.006 | 0.394 @ 0.65 | 0.796 | 0.377 ± 0.036 | 5.7 | 156/137/155 | 0.477 ± 0.007 | 0.074 | 0.745 | 2.54 |
| adam-tanh-rep4-adam_alpha2-e200 | 0.105 ± 0.004 | 0.651 ± 0.002 | 0.361 @ 0.73 | 0.786 | 0.307 ± 0.031 | 6.0 | 132/131/125 | 0.460 ± 0.013 | 0.079 | 0.742 | 2.66 |
| momentum-tanh-rep8-e100 | 0.091 ± 0.013 | 0.645 ± 0.011 | 0.315 @ 0.74 | 0.777 | 0.239 ± 0.078 | 5.7 | 155/160/134 | 0.485 ± 0.013 | 0.102 | 0.727 | 3.58 |
| adam-tanh-rep8-adam_alpha2-e200 | 0.098 ± 0.027 | 0.646 ± 0.017 | 0.324 @ 0.74 | 0.776 | 0.297 ± 0.032 | 5.0 | 177/176/88 | 0.437 ± 0.042 | 0.086 | 0.735 | 2.95 |
| adam-tanh-rep2-adam_alpha2-hn4-e100 | 0.078 ± 0.012 | 0.626 ± 0.011 | 0.365 @ 0.68 | 0.791 | 0.298 ± 0.012 | 5.7 | 105/136/153 | 0.460 ± 0.025 | 0.099 | 0.679 | 2.15 |
| default-e100 | 0.086 ± 0.013 | 0.630 ± 0.008 | 0.388 @ 0.67 | 0.797 | 0.309 ± 0.031 | 6.7 | 94/138/113 | 0.479 ± 0.039 | 0.102 | 0.692 | 3.37 |
| adam-tanh-rep2-adam_alpha2-e100 | 0.088 ± 0.002 | 0.623 ± 0.005 | 0.408 @ 0.65 | 0.801 | 0.380 ± 0.018 | 6.0 | 136/132/136 | 0.492 ± 0.008 | 0.075 | 0.742 | 1.90 |

</details>

<details><summary>dbpedia: all configs</summary>

**dbpedia_minilml6v2_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.029 ± 0.004 | 0.643 ± 0.011 | 0.724 @ 0.62 | 0.881 | 0.079 ± 0.013 | 6.0 | 236/309/239 | 0.473 ± 0.023 | 0.155 | 0.680 | 2.41 |
| momentum-clip-rep2 | 0.043 ± 0.008 | 0.669 ± 0.012 | 0.703 @ 0.67 | 0.871 | 0.086 ± 0.003 | 7.0 | 162/305/218 | 0.460 ± 0.047 | 0.154 | 0.695 | 2.43 |
| momentum-clip-rep4 | 0.047 ± 0.008 | 0.676 ± 0.008 | 0.695 @ 0.68 | 0.867 | 0.096 ± 0.005 | 6.7 | 286/146/233 | 0.442 ± 0.025 | 0.153 | 0.716 | 2.36 |
| momentum-clip-rep8 | 0.050 ± 0.015 | 0.676 ± 0.015 | 0.683 @ 0.69 | 0.862 | 0.095 ± 0.004 | 6.7 | 166/322/324 | 0.447 ± 0.026 | 0.151 | 0.719 | 2.69 |
| momentum-tanh-rep0.5 | 0.019 ± 0.003 | 0.599 ± 0.011 | 0.754 @ 0.55 | 0.891 | 0.073 ± 0.011 | 7.0 | 173/319/296 | 0.494 ± 0.027 | 0.138 | 0.625 | 2.99 |
| momentum-tanh-rep1 | 0.026 ± 0.003 | 0.629 ± 0.009 | 0.747 @ 0.59 | 0.889 | 0.103 ± 0.017 | 6.7 | 170/298/218 | 0.506 ± 0.039 | 0.141 | 0.658 | 2.90 |
| momentum-tanh-rep2 | 0.033 ± 0.003 | 0.651 ± 0.004 | 0.728 @ 0.63 | 0.881 | 0.099 ± 0.013 | 6.7 | 234/183/240 | 0.521 ± 0.031 | 0.145 | 0.681 | 2.75 |
| momentum-tanh-rep4 | 0.043 ± 0.010 | 0.667 ± 0.017 | 0.696 @ 0.67 | 0.869 | 0.108 ± 0.012 | 7.3 | 164/299/211 | 0.457 ± 0.035 | 0.149 | 0.703 | 2.80 |
| momentum-tanh-rep8 | 0.055 ± 0.011 | 0.682 ± 0.011 | 0.688 @ 0.70 | 0.862 | 0.091 ± 0.001 | 6.0 | 181/284/150 | 0.438 ± 0.040 | 0.156 | 0.714 | 2.95 |
| momentum-tanh-rep16 | 0.051 ± 0.011 | 0.682 ± 0.011 | 0.681 @ 0.70 | 0.859 | 0.073 ± 0.005 | 6.3 | 193/284/318 | 0.398 ± 0.029 | 0.175 | 0.710 | 2.83 |
| adam-tanh-rep0.5 | 0.017 ± 0.003 | 0.575 ± 0.013 | 0.687 @ 0.52 | 0.886 | 0.063 ± 0.007 | 6.0 | 314/202/236 | 0.413 ± 0.016 | 0.111 | 0.629 | 1.45 |
| adam-tanh-rep1 | 0.021 ± 0.004 | 0.603 ± 0.012 | 0.726 @ 0.56 | 0.887 | 0.078 ± 0.006 | 7.0 | 201/296/270 | 0.426 ± 0.036 | 0.117 | 0.638 | 1.41 |
| adam-tanh-rep2 | 0.028 ± 0.006 | 0.627 ± 0.014 | 0.676 @ 0.60 | 0.879 | 0.088 ± 0.004 | 6.3 | 188/265/159 | 0.404 ± 0.026 | 0.122 | 0.662 | 1.40 |
| adam-tanh-rep4 | 0.037 ± 0.003 | 0.644 ± 0.004 | 0.622 @ 0.64 | 0.870 | 0.079 ± 0.003 | 6.3 | 180/156/145 | 0.412 ± 0.025 | 0.126 | 0.655 | 1.60 |
| adam-tanh-rep8 | 0.024 ± 0.003 | 0.612 ± 0.010 | 0.732 @ 0.58 | 0.876 | 0.085 ± 0.015 | 6.7 | 187/264/198 | 0.399 ± 0.015 | 0.129 | 0.637 | 1.42 |
| adam-tanh-rep16 | 0.016 ± 0.004 | 0.557 ± 0.022 | 0.680 @ 0.51 | 0.871 | 0.066 ± 0.005 | 7.0 | 189/237/164 | 0.342 ± 0.020 | 0.131 | 0.632 | 1.31 |
| adam-tanh-rep1-adam_alpha2 | 0.024 ± 0.001 | 0.612 ± 0.004 | 0.629 @ 0.58 | 0.879 | 0.093 ± 0.013 | 6.0 | 205/213/193 | 0.440 ± 0.007 | 0.101 | 0.653 | 1.52 |
| adam-tanh-rep2-adam_alpha2 | 0.032 ± 0.008 | 0.638 ± 0.015 | 0.679 @ 0.62 | 0.874 | 0.094 ± 0.005 | 6.0 | 175/291/185 | 0.377 ± 0.023 | 0.109 | 0.664 | 1.37 |
| adam-tanh-rep4-adam_alpha2 | 0.036 ± 0.003 | 0.649 ± 0.003 | 0.692 @ 0.64 | 0.869 | 0.107 ± 0.008 | 6.7 | 179/250/158 | 0.379 ± 0.043 | 0.116 | 0.680 | 1.49 |
| adam-tanh-rep8-adam_alpha2 | 0.033 ± 0.004 | 0.645 ± 0.005 | 0.709 @ 0.64 | 0.866 | 0.094 ± 0.003 | 6.3 | 172/287/272 | 0.339 ± 0.025 | 0.128 | 0.674 | 1.48 |
| adam-tanh-rep1-adam_alpha2-hn16 | 0.022 ± 0.004 | 0.609 ± 0.016 | 0.735 @ 0.57 | 0.886 | 0.047 ± 0.005 | 6.7 | 294/187/159 | 0.436 ± 0.024 | 0.137 | 0.591 | 2.18 |
| adam-tanh-rep1-adam_alpha2-hn16-excl | 0.020 ± 0.003 | 0.605 ± 0.012 | 0.725 @ 0.56 | 0.882 | 0.051 ± 0.001 | 6.0 | 186/309/204 | 0.416 ± 0.033 | 0.137 | 0.588 | 2.32 |
| adam-tanh-rep1-adam_alpha2-hn4 | 0.031 ± 0.002 | 0.643 ± 0.004 | 0.730 @ 0.62 | 0.882 | 0.071 ± 0.009 | 5.7 | 187/179/204 | 0.496 ± 0.013 | 0.127 | 0.653 | 2.34 |
| adam-tanh-rep1-adam_alpha2-hn4-excl | 0.032 ± 0.002 | 0.643 ± 0.004 | 0.732 @ 0.62 | 0.883 | 0.072 ± 0.005 | 6.7 | 181/163/170 | 0.477 ± 0.010 | 0.127 | 0.650 | 2.39 |
| adam-tanh-rep4-adam_alpha2-hn16 | 0.024 ± 0.003 | 0.620 ± 0.007 | 0.705 @ 0.60 | 0.873 | 0.045 ± 0.003 | 7.0 | 248/175/182 | 0.375 ± 0.016 | 0.158 | 0.550 | 2.16 |
| adam-tanh-rep4-adam_alpha2-hn16-excl | 0.024 ± 0.007 | 0.614 ± 0.022 | 0.698 @ 0.59 | 0.872 | 0.043 ± 0.001 | 7.7 | 186/161/318 | 0.377 ± 0.020 | 0.159 | 0.548 | 2.24 |
| adam-tanh-rep4-adam_alpha2-hn4 | 0.040 ± 0.011 | 0.661 ± 0.014 | 0.689 @ 0.66 | 0.865 | 0.070 ± 0.004 | 6.3 | 268/150/326 | 0.426 ± 0.031 | 0.149 | 0.641 | 2.40 |
| adam-tanh-rep4-adam_alpha2-hn4-excl | 0.043 ± 0.009 | 0.668 ± 0.011 | 0.701 @ 0.67 | 0.868 | 0.070 ± 0.005 | 6.7 | 255/159/246 | 0.410 ± 0.035 | 0.149 | 0.641 | 2.31 |
| momentum-tanh-rep1-hn16 | 0.023 ± 0.005 | 0.615 ± 0.020 | 0.717 @ 0.58 | 0.884 | 0.052 ± 0.006 | 6.7 | 159/180/302 | 0.488 ± 0.042 | 0.182 | 0.587 | 3.76 |
| momentum-tanh-rep1-hn4 | 0.031 ± 0.003 | 0.649 ± 0.006 | 0.727 @ 0.63 | 0.882 | 0.071 ± 0.001 | 6.7 | 300/222/198 | 0.496 ± 0.036 | 0.165 | 0.660 | 3.77 |
| default-e100 | 0.030 ± 0.004 | 0.645 ± 0.012 | 0.710 @ 0.63 | 0.875 | 0.087 ± 0.008 | 7.0 | 254/247/331 | 0.469 ± 0.026 | 0.165 | 0.689 | 4.52 |
| momentum-tanh-rep1-e100 | 0.031 ± 0.001 | 0.646 ± 0.002 | 0.741 @ 0.62 | 0.887 | 0.123 ± 0.006 | 7.7 | 197/199/186 | 0.593 ± 0.009 | 0.152 | 0.664 | 6.04 |
| adam-tanh-rep2-adam_alpha2-e100 | 0.032 ± 0.003 | 0.648 ± 0.006 | 0.719 @ 0.63 | 0.874 | 0.123 ± 0.006 | 7.0 | 199/249/292 | 0.448 ± 0.018 | 0.118 | 0.702 | 2.71 |
| adam-tanh-rep8-adam_alpha2-e100 | 0.077 ± 0.020 | 0.699 ± 0.014 | 0.665 @ 0.74 | 0.849 | 0.113 ± 0.010 | 7.0 | 166/302/151 | 0.400 ± 0.024 | 0.132 | 0.724 | 2.35 |
| default-e200 | 0.031 ± 0.008 | 0.648 ± 0.020 | 0.710 @ 0.63 | 0.876 | 0.105 ± 0.007 | 7.7 | 312/216/312 | 0.485 ± 0.044 | 0.170 | 0.687 | 9.69 |
| momentum-clip-rep4-e100 | 0.069 ± 0.013 | 0.700 ± 0.009 | 0.682 @ 0.73 | 0.860 | 0.116 ± 0.009 | 6.7 | 172/163/270 | 0.483 ± 0.047 | 0.162 | 0.743 | 5.08 |
| momentum-tanh-rep2-e100 | 0.035 ± 0.005 | 0.658 ± 0.010 | 0.723 @ 0.64 | 0.879 | 0.113 ± 0.008 | 7.7 | 286/239/200 | 0.504 ± 0.013 | 0.157 | 0.699 | 5.93 |
| adam-tanh-rep2-e100 | 0.033 ± 0.003 | 0.651 ± 0.007 | 0.725 @ 0.63 | 0.877 | 0.113 ± 0.006 | 6.7 | 251/241/205 | 0.493 ± 0.016 | 0.131 | 0.691 | 2.79 |
| adam-tanh-rep1-adam_alpha2-e100 | 0.034 ± 0.005 | 0.646 ± 0.009 | 0.661 @ 0.63 | 0.880 | 0.122 ± 0.017 | 6.3 | 160/215/200 | 0.445 ± 0.026 | 0.116 | 0.678 | 3.00 |
| adam-tanh-rep4-adam_alpha2-e100 | 0.037 ± 0.003 | 0.659 ± 0.006 | 0.700 @ 0.66 | 0.864 | 0.122 ± 0.004 | 6.7 | 271/298/323 | 0.412 ± 0.014 | 0.123 | 0.718 | 2.65 |
| adam-tanh-rep2-adam_alpha2-e200 | 0.033 ± 0.003 | 0.649 ± 0.006 | 0.716 @ 0.63 | 0.873 | 0.116 ± 0.006 | 7.0 | 284/252/224 | 0.460 ± 0.002 | 0.115 | 0.714 | 5.74 |
| adam-tanh-rep4-adam_alpha2-e200 | 0.058 ± 0.015 | 0.683 ± 0.017 | 0.675 @ 0.70 | 0.856 | 0.135 ± 0.013 | 7.3 | 169/310/150 | 0.441 ± 0.041 | 0.122 | 0.742 | 5.65 |
| momentum-tanh-rep8-e100 | 0.088 ± 0.029 | 0.707 ± 0.019 | 0.656 @ 0.76 | 0.850 | 0.105 ± 0.005 | 6.7 | 168/310/151 | 0.476 ± 0.036 | 0.171 | 0.731 | 5.72 |
| adam-tanh-rep8-adam_alpha2-e200 | 0.110 ± 0.004 | 0.721 ± 0.002 | 0.647 @ 0.79 | 0.842 | 0.131 ± 0.010 | 6.7 | 174/179/169 | 0.472 ± 0.016 | 0.133 | 0.749 | 5.15 |
| adam-tanh-rep2-adam_alpha2-hn4-e100 | 0.049 ± 0.005 | 0.676 ± 0.004 | 0.706 @ 0.68 | 0.869 | 0.074 ± 0.002 | 6.7 | 209/153/167 | 0.495 ± 0.036 | 0.149 | 0.677 | 3.96 |

</details>

<details><summary>cifar100: all configs</summary>

**cifar100_evoc_bench_X**

| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0.193 ± 0.018 | 0.782 ± 0.006 | 0.832 @ 0.79 | 0.924 | 0.232 ± 0.024 | 6.0 | 113/103/104 | 0.542 ± 0.021 | 0.210 | 0.736 | 0.84 |
| momentum-clip-rep2 | 0.202 ± 0.019 | 0.785 ± 0.007 | 0.843 @ 0.79 | 0.921 | 0.209 ± 0.026 | 5.7 | 114/117/109 | 0.561 ± 0.005 | 0.206 | 0.766 | 0.49 |
| momentum-clip-rep4 | 0.213 ± 0.031 | 0.784 ± 0.012 | 0.821 @ 0.80 | 0.913 | 0.242 ± 0.020 | 5.0 | 109/118/136 | 0.496 ± 0.026 | 0.202 | 0.783 | 0.48 |
| momentum-clip-rep8 | 0.239 ± 0.029 | 0.791 ± 0.010 | 0.812 @ 0.82 | 0.911 | 0.255 ± 0.039 | 5.7 | 121/130/111 | 0.517 ± 0.029 | 0.197 | 0.798 | 0.81 |
| momentum-tanh-rep0.5 | 0.138 ± 0.015 | 0.764 ± 0.010 | 0.862 @ 0.74 | 0.939 | 0.149 ± 0.026 | 5.0 | 115/95/95 | 0.611 ± 0.038 | 0.192 | 0.716 | 0.81 |
| momentum-tanh-rep1 | 0.162 ± 0.027 | 0.773 ± 0.011 | 0.845 @ 0.76 | 0.932 | 0.226 ± 0.032 | 5.3 | 114/94/103 | 0.587 ± 0.023 | 0.194 | 0.737 | 0.57 |
| momentum-tanh-rep2 | 0.201 ± 0.012 | 0.785 ± 0.005 | 0.816 @ 0.79 | 0.922 | 0.223 ± 0.021 | 5.3 | 113/102/104 | 0.591 ± 0.027 | 0.195 | 0.757 | 0.90 |
| momentum-tanh-rep4 | 0.229 ± 0.023 | 0.792 ± 0.007 | 0.820 @ 0.81 | 0.917 | 0.255 ± 0.017 | 5.0 | 118/103/107 | 0.558 ± 0.026 | 0.200 | 0.778 | 0.55 |
| momentum-tanh-rep8 | 0.228 ± 0.013 | 0.790 ± 0.003 | 0.825 @ 0.81 | 0.913 | 0.229 ± 0.013 | 5.7 | 115/122/121 | 0.554 ± 0.004 | 0.209 | 0.780 | 0.52 |
| momentum-tanh-rep16 | 0.260 ± 0.028 | 0.793 ± 0.006 | 0.760 @ 0.83 | 0.904 | 0.260 ± 0.028 | 4.0 | 66/133/110 | 0.387 ± 0.058 | 0.232 | 0.711 | 0.74 |
| adam-tanh-rep0.5 | 0.219 ± 0.036 | 0.783 ± 0.007 | 0.681 @ 0.80 | 0.918 | 0.219 ± 0.036 | 4.7 | 85/74/74 | 0.570 ± 0.046 | 0.158 | 0.688 | 0.34 |
| adam-tanh-rep1 | 0.219 ± 0.056 | 0.782 ± 0.013 | 0.732 @ 0.80 | 0.919 | 0.238 ± 0.034 | 5.0 | 77/93/80 | 0.459 ± 0.054 | 0.164 | 0.707 | 0.27 |
| adam-tanh-rep2 | 0.196 ± 0.064 | 0.773 ± 0.016 | 0.771 @ 0.78 | 0.917 | 0.238 ± 0.049 | 4.7 | 96/112/78 | 0.394 ± 0.043 | 0.170 | 0.719 | 0.30 |
| adam-tanh-rep4 | 0.232 ± 0.018 | 0.789 ± 0.002 | 0.783 @ 0.81 | 0.917 | 0.232 ± 0.018 | 5.0 | 91/96/84 | 0.477 ± 0.015 | 0.175 | 0.724 | 0.40 |
| adam-tanh-rep8 | 0.199 ± 0.016 | 0.781 ± 0.001 | 0.806 @ 0.79 | 0.922 | 0.232 ± 0.032 | 5.0 | 91/97/89 | 0.444 ± 0.011 | 0.181 | 0.712 | 0.27 |
| adam-tanh-rep16 | 0.133 ± 0.006 | 0.752 ± 0.003 | 0.829 @ 0.74 | 0.929 | 0.136 ± 0.007 | 5.3 | 102/91/91 | 0.409 ± 0.013 | 0.191 | 0.699 | 0.28 |
| adam-tanh-rep1-adam_alpha2 | 0.185 ± 0.096 | 0.762 ± 0.029 | 0.762 @ 0.77 | 0.917 | 0.197 ± 0.086 | 4.3 | 115/98/71 | 0.368 ± 0.083 | 0.142 | 0.731 | 0.39 |
| adam-tanh-rep2-adam_alpha2 | 0.205 ± 0.025 | 0.779 ± 0.007 | 0.776 @ 0.80 | 0.915 | 0.222 ± 0.014 | 5.0 | 88/98/103 | 0.462 ± 0.020 | 0.149 | 0.731 | 0.23 |
| adam-tanh-rep4-adam_alpha2 | 0.217 ± 0.093 | 0.776 ± 0.023 | 0.767 @ 0.80 | 0.907 | 0.312 ± 0.115 | 4.3 | 127/132/80 | 0.397 ± 0.093 | 0.157 | 0.750 | 0.24 |
| adam-tanh-rep8-adam_alpha2 | 0.216 ± 0.018 | 0.785 ± 0.005 | 0.811 @ 0.80 | 0.914 | 0.216 ± 0.018 | 4.3 | 105/107/114 | 0.459 ± 0.019 | 0.171 | 0.743 | 0.30 |
| adam-tanh-rep1-adam_alpha2-hn16 | 0.148 ± 0.017 | 0.764 ± 0.007 | 0.852 @ 0.75 | 0.934 | 0.148 ± 0.017 | 5.0 | 90/107/90 | 0.498 ± 0.004 | 0.215 | 0.605 | 0.58 |
| adam-tanh-rep1-adam_alpha2-hn16-excl | 0.151 ± 0.018 | 0.766 ± 0.006 | 0.854 @ 0.75 | 0.935 | 0.151 ± 0.018 | 5.0 | 93/96/89 | 0.501 ± 0.024 | 0.218 | 0.608 | 0.51 |
| adam-tanh-rep1-adam_alpha2-hn4 | 0.217 ± 0.025 | 0.792 ± 0.008 | 0.830 @ 0.80 | 0.929 | 0.227 ± 0.010 | 4.7 | 102/91/91 | 0.572 ± 0.013 | 0.182 | 0.704 | 0.51 |
| adam-tanh-rep1-adam_alpha2-hn4-excl | 0.178 ± 0.057 | 0.773 ± 0.020 | 0.833 @ 0.77 | 0.926 | 0.178 ± 0.057 | 4.7 | 119/116/89 | 0.451 ± 0.048 | 0.182 | 0.700 | 0.60 |
| adam-tanh-rep4-adam_alpha2-hn16 | 0.149 ± 0.018 | 0.759 ± 0.007 | 0.841 @ 0.76 | 0.925 | 0.152 ± 0.013 | 4.7 | 91/110/90 | 0.433 ± 0.008 | 0.243 | 0.563 | 0.54 |
| adam-tanh-rep4-adam_alpha2-hn16-excl | 0.141 ± 0.018 | 0.756 ± 0.009 | 0.851 @ 0.75 | 0.926 | 0.163 ± 0.019 | 4.7 | 111/108/96 | 0.408 ± 0.013 | 0.248 | 0.564 | 0.61 |
| adam-tanh-rep4-adam_alpha2-hn4 | 0.223 ± 0.027 | 0.790 ± 0.008 | 0.831 @ 0.81 | 0.920 | 0.223 ± 0.027 | 4.3 | 96/108/121 | 0.493 ± 0.019 | 0.216 | 0.675 | 0.57 |
| adam-tanh-rep4-adam_alpha2-hn4-excl | 0.207 ± 0.003 | 0.785 ± 0.001 | 0.840 @ 0.80 | 0.919 | 0.207 ± 0.003 | 4.0 | 108/106/118 | 0.508 ± 0.022 | 0.215 | 0.678 | 0.48 |
| momentum-tanh-rep1-hn16 | 0.147 ± 0.023 | 0.764 ± 0.011 | 0.853 @ 0.75 | 0.934 | 0.160 ± 0.019 | 5.0 | 101/107/96 | 0.579 ± 0.008 | 0.276 | 0.606 | 0.77 |
| momentum-tanh-rep1-hn4 | 0.187 ± 0.036 | 0.783 ± 0.009 | 0.845 @ 0.78 | 0.931 | 0.204 ± 0.030 | 5.7 | 111/111/99 | 0.599 ± 0.045 | 0.232 | 0.729 | 0.94 |
| default-e100 | 0.213 ± 0.015 | 0.788 ± 0.005 | 0.823 @ 0.80 | 0.922 | 0.213 ± 0.015 | 5.3 | 112/104/106 | 0.581 ± 0.032 | 0.223 | 0.745 | 1.17 |
| momentum-tanh-rep1-e100 | 0.219 ± 0.058 | 0.787 ± 0.012 | 0.783 @ 0.80 | 0.921 | 0.230 ± 0.050 | 4.7 | 104/79/103 | 0.539 ± 0.093 | 0.210 | 0.746 | 1.06 |
| adam-tanh-rep2-adam_alpha2-e100 | 0.232 ± 0.057 | 0.788 ± 0.018 | 0.795 @ 0.81 | 0.912 | 0.281 ± 0.027 | 5.0 | 123/103/94 | 0.446 ± 0.055 | 0.163 | 0.783 | 0.73 |
| adam-tanh-rep8-adam_alpha2-e100 | 0.223 ± 0.018 | 0.778 ± 0.006 | 0.777 @ 0.82 | 0.896 | 0.340 ± 0.017 | 4.3 | 142/139/145 | 0.447 ± 0.002 | 0.182 | 0.782 | 0.70 |
| default-e200 | 0.199 ± 0.014 | 0.784 ± 0.005 | 0.832 @ 0.79 | 0.922 | 0.223 ± 0.014 | 5.0 | 118/107/108 | 0.607 ± 0.021 | 0.227 | 0.747 | 2.16 |
| momentum-clip-rep4-e100 | 0.239 ± 0.024 | 0.790 ± 0.009 | 0.801 @ 0.82 | 0.907 | 0.272 ± 0.024 | 5.3 | 138/117/117 | 0.566 ± 0.030 | 0.211 | 0.797 | 1.04 |
| momentum-tanh-rep2-e100 | 0.237 ± 0.021 | 0.793 ± 0.006 | 0.791 @ 0.81 | 0.915 | 0.279 ± 0.017 | 5.3 | 105/109/102 | 0.614 ± 0.026 | 0.214 | 0.777 | 1.24 |
| adam-tanh-rep2-e100 | 0.225 ± 0.003 | 0.788 ± 0.001 | 0.790 @ 0.81 | 0.914 | 0.225 ± 0.003 | 5.3 | 101/106/100 | 0.577 ± 0.024 | 0.181 | 0.770 | 0.39 |
| adam-tanh-rep1-adam_alpha2-e100 | 0.209 ± 0.034 | 0.786 ± 0.008 | 0.803 @ 0.79 | 0.922 | 0.213 ± 0.032 | 6.0 | 99/103/86 | 0.510 ± 0.045 | 0.162 | 0.752 | 0.47 |
| adam-tanh-rep4-adam_alpha2-e100 | 0.205 ± 0.038 | 0.777 ± 0.017 | 0.796 @ 0.80 | 0.904 | 0.205 ± 0.038 | 4.7 | 144/114/116 | 0.449 ± 0.040 | 0.169 | 0.793 | 0.38 |
| adam-tanh-rep2-adam_alpha2-e200 | 0.209 ± 0.015 | 0.780 ± 0.005 | 0.784 @ 0.80 | 0.906 | 0.209 ± 0.015 | 4.3 | 111/114/116 | 0.489 ± 0.011 | 0.156 | 0.785 | 0.73 |
| adam-tanh-rep4-adam_alpha2-e200 | 0.291 ± 0.049 | 0.799 ± 0.012 | 0.775 @ 0.84 | 0.902 | 0.291 ± 0.049 | 4.3 | 103/128/108 | 0.475 ± 0.056 | 0.164 | 0.804 | 0.95 |
| adam-tanh-rep2-adam_alpha2-hn4-e100 | 0.217 ± 0.020 | 0.789 ± 0.005 | 0.832 @ 0.80 | 0.920 | 0.217 ± 0.020 | 5.3 | 111/116/110 | 0.545 ± 0.020 | 0.212 | 0.729 | 0.95 |
| momentum-tanh-rep8-e100 | 0.216 ± 0.064 | 0.775 ± 0.023 | 0.773 @ 0.81 | 0.897 | 0.216 ± 0.064 | 4.3 | 145/166/110 | 0.387 ± 0.069 | 0.229 | 0.776 | 1.38 |
| adam-tanh-rep8-adam_alpha2-e200 | 0.227 ± 0.027 | 0.776 ± 0.011 | 0.760 @ 0.82 | 0.890 | 0.227 ± 0.027 | 4.0 | 135/171/145 | 0.407 ± 0.042 | 0.181 | 0.790 | 0.73 |


</details>

## MNIST and Fashion-MNIST

### Findings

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

### Setup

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
- Reproduce: `python benchmarks/layout_quality_eval.py --legacy-base --datasets mnist fashion
  --seeds 3 --stage a b` (likewise `c`, `d epochs`), `--node-embedding-dim 12`
  for the 12-D check, `python benchmarks/layout_timing.py --legacy-base --epochs 50 200`, and
  `python benchmarks/summarize_layout_eval.py benchmarks/results/layout_eval_json/*.json`
  for these tables. Raw results are in `layout_eval_json/`.

Columns below: ARI / AMI / clustered ARI @ coverage are for the layer closest
to the class count; values are mean ± std over the 3 seeds; "clusters@closest"
lists that layer's cluster count per seed.

### (a) Gradient cap × repulsion strength (momentum), and (b) Adam × strength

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

### (c) Hard negatives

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

### (d) Retune of the winners, and 100 epochs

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

### 12-dimensional embedding (`--node-embedding-dim 12`)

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
