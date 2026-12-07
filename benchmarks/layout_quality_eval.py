"""Grid evaluation of node-embedding (layout) options for EVoC clustering quality.

For each dataset and seed, the k-NN graph, fuzzy graph and label-propagation
initialisation are computed once (exactly as ``evoc_clusters`` does). Then for
each layout config, ``node_embedding`` runs from a copy of that initialisation
and the same random state, and ``cluster_embedding`` clusters the result.

Configs are dicts of keyword arguments for ``evoc.node_embedding.node_embedding``
on top of the ones ``evoc_clusters`` passes, plus a ``"name"`` and an optional
``"cluster"`` dict of ``cluster_embedding`` overrides, e.g.::

    [{"name": "default"},
     {"name": "adam-tanh-rep4", "optimizer": "adam", "gradient_cap": "tanh",
      "repulsion_strength": 4.0},
     {"name": "hardneg", "optimizer": "adam", "negative_selection_range": 0.1,
      "exclude_graph_neighbors": true}]

Layout options (``optimizer``: 'momentum' | 'adam' | 'legacy_hogwild',
``gradient_cap``: 'clip' | 'tanh', ``repulsion_strength``,
``negative_selection_range`` as a fraction of n, ``exclude_graph_neighbors``,
``use_lookup_table``, ``adam_alpha``, ``init_rescale``, ...) are passed only if
``node_embedding``'s signature has them; a config that needs an option it
doesn't have is skipped and listed, so the script also runs against older
EVoC versions. ``--stage a b ...`` runs the staged grids in ``STAGES`` (see
benchmarks/results/layout_eval.md) instead of the built-in grid.

Reported per dataset and config (mean ± std over seeds):

* ARI / AMI with the labels for the layer whose cluster count is closest to
  the number of classes and for the best layer (highest ARI), each both with
  noise counted as its own class and on clustered points only (with coverage);
* number of layers and clusters; ARI between seeds (closest-to-class-count
  layer of one seed against the layer of the other with the closest cluster
  count, over all ordered pairs);
* the fraction of each point's k-NN-graph neighbours (k=15, excluding itself)
  found among its 15 nearest neighbours in the embedding;
* silhouette of the closest layer on non-noise points in the embedding (sampled
  to 10,000 points); layout and clustering time.

Usage::

    python benchmarks/layout_quality_eval.py \\
        [--datasets mnist fashion npy:X.npy:y.npy] [--seeds 3] \\
        [--configs grid.json | '<json list>' | grid.py (defines CONFIGS)] \\
        [--names default adam-tanh] [--order shuffled|sorted] [--n-threads 8] \\
        [--max-rows 10000] [--json out.json]
"""
import argparse
import ast
import copy
import inspect
import json
import os
import runpy
import sys
import time

import numba
import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_stage_bench import (  # noqa: E402
    StageRecorder,
    compute_init,
    add_common_args,
    build_graph_and_init,
    clustering_kwargs,
    dataset_name,
    embedding_kwargs,
    evoc_defaults,
    filter_kwargs,
    git_revision,
    load_dataset,
    run_metadata,
    write_json,
)
from predict_update_bench import closest_layer, mean_std, n_clusters, table  # noqa: E402

from evoc.clustering import cluster_embedding  # noqa: E402
from evoc.node_embedding import node_embedding  # noqa: E402
from evoc.numba_kdtree import build_kdtree, parallel_tree_query  # noqa: E402

STRENGTHS = (0.5, 1, 2, 4, 8, 16)


def _strength_grid(prefix, strengths=STRENGTHS, **options):
    return [
        {"name": f"{prefix}-rep{r:g}", **options, "repulsion_strength": float(r)}
        for r in strengths
    ]


# Staged grids (``--stage``). Stages c, d and epochs build on the winners of
# the earlier stages; the settings below are the ones chosen in
# benchmarks/results/layout_eval.md.
STAGES = {
    # (a) gradient cap x repulsion strength with the momentum optimizer
    "a": _strength_grid("momentum-clip", optimizer="momentum", gradient_cap="clip")
    + _strength_grid("momentum-tanh", optimizer="momentum", gradient_cap="tanh"),
    # (b) Adam x repulsion strength, with each cap
    "b": _strength_grid("adam-tanh", optimizer="adam", gradient_cap="tanh")
    + _strength_grid("adam-clip", optimizer="adam", gradient_cap="clip"),
}


def _hard_negative_grid(prefix, **options):
    return [
        {
            "name": f"{prefix}-hn{label}{'-excl' if exclude else ''}",
            **options,
            "negative_selection_range": fraction,
            "exclude_graph_neighbors": exclude,
        }
        for label, fraction in (("16", 1 / 16), ("4", 1 / 4))
        for exclude in (False, True)
    ]


# (c) hard negatives (range n/16 or n/4, with and without excluding graph
# neighbours) on the best Adam settings of (b) -- tanh cap, strength 1-2 --
# on a high strength, and on the best momentum setting of (a)
STAGES["c"] = [
    config
    for strength in (1.0, 2.0, 8.0)
    for config in _hard_negative_grid(
        f"adam-tanh-rep{strength:g}",
        optimizer="adam",
        gradient_cap="tanh",
        repulsion_strength=strength,
    )
] + _hard_negative_grid(
    "momentum-tanh-rep1", optimizer="momentum", gradient_cap="tanh"
)
# (d) a small learning-rate / initial-scale retune around the winners of (a)
# and (b): momentum + tanh at strength 1 (the best overall) and Adam + tanh at
# strengths 1 and 2
MOMENTUM_TANH = dict(optimizer="momentum", gradient_cap="tanh")
ADAM_TANH = dict(optimizer="adam", gradient_cap="tanh")
STAGES["d"] = (
    [
        {"name": f"momentum-tanh-rep1-alpha{a:g}", **MOMENTUM_TANH, "initial_alpha": a}
        for a in (0.05, 0.2)
    ]
    + [
        {"name": f"momentum-tanh-rep{r:g}", **MOMENTUM_TANH, "repulsion_strength": r}
        for r in (0.75, 1.5)
    ]
    + [
        {"name": f"adam-tanh-rep{r:g}-adam_alpha{a:g}", **ADAM_TANH,
         "repulsion_strength": r, "adam_alpha": a}
        for r in (1.0, 2.0)
        for a in (0.5, 2.0)
    ]
    + [
        {"name": f"adam-tanh-rep{r:g}-init{f:g}", **ADAM_TANH, "repulsion_strength": r,
         "init_rescale": "isotropic", "init_scale_factor": f}
        for r in (1.0, 2.0)
        for f in (0.5, 1.0, 2.0)
    ]
)
# n_epochs = 100 for the top configs
STAGES["epochs"] = [
    {"name": "default-e100", "n_epochs": 100},
    {"name": "momentum-clip-rep2-e100", "repulsion_strength": 2.0, "n_epochs": 100},
    {"name": "momentum-tanh-rep1-e100", **MOMENTUM_TANH, "n_epochs": 100},
    {"name": "adam-tanh-rep1-e100", **ADAM_TANH, "n_epochs": 100},
    {"name": "adam-tanh-rep2-e100", **ADAM_TANH, "repulsion_strength": 2.0,
     "n_epochs": 100},
    {"name": "adam-tanh-rep8-e100", **ADAM_TANH, "repulsion_strength": 8.0,
     "n_epochs": 100},
    {"name": "adam-tanh-rep2-adam_alpha2-e100", **ADAM_TANH, "repulsion_strength": 2.0,
     "adam_alpha": 2.0, "n_epochs": 100},
]
# Grid for fine-grained sets (many classes; benchmarks/make_finegrained_sets.py):
# repulsion strength with each optimizer / cap, Adam's step size, hard
# negatives at low and high strength, and 100 epochs
STAGES["fine"] = (
    _strength_grid("momentum-clip", (2, 4, 8), optimizer="momentum", gradient_cap="clip")
    + _strength_grid("momentum-tanh", optimizer="momentum", gradient_cap="tanh")
    + _strength_grid("adam-tanh", optimizer="adam", gradient_cap="tanh")
    + [
        {"name": f"adam-tanh-rep{r:g}-adam_alpha2", **ADAM_TANH,
         "repulsion_strength": float(r), "adam_alpha": 2.0}
        for r in (1, 2, 4, 8)
    ]
    + [
        config
        for strength in (1.0, 4.0)
        for config in _hard_negative_grid(
            f"adam-tanh-rep{strength:g}-adam_alpha2",
            **ADAM_TANH,
            repulsion_strength=strength,
            adam_alpha=2.0,
        )
    ]
    + [
        c
        for c in _hard_negative_grid("momentum-tanh-rep1", **MOMENTUM_TANH)
        if not c["exclude_graph_neighbors"]
    ]
    + [
        {"name": "default-e100", "n_epochs": 100},
        {"name": "momentum-tanh-rep1-e100", **MOMENTUM_TANH, "n_epochs": 100},
        {"name": "adam-tanh-rep2-adam_alpha2-e100", **ADAM_TANH,
         "repulsion_strength": 2.0, "adam_alpha": 2.0, "n_epochs": 100},
        {"name": "adam-tanh-rep8-adam_alpha2-e100", **ADAM_TANH,
         "repulsion_strength": 8.0, "adam_alpha": 2.0, "n_epochs": 100},
    ]
)
# Longer layouts on the fine-grained sets, where 100 epochs helped
STAGES["fine-epochs"] = [
    {"name": "default-e100", "n_epochs": 100},
    {"name": "default-e200", "n_epochs": 200},
    {"name": "momentum-clip-rep4-e100", "repulsion_strength": 4.0, "n_epochs": 100},
    {"name": "momentum-tanh-rep2-e100", **MOMENTUM_TANH, "repulsion_strength": 2.0,
     "n_epochs": 100},
    {"name": "adam-tanh-rep2-e100", **ADAM_TANH, "repulsion_strength": 2.0,
     "n_epochs": 100},
] + [
    {"name": f"adam-tanh-rep{r:g}-adam_alpha2-e{e}", **ADAM_TANH,
     "repulsion_strength": float(r), "adam_alpha": 2.0, "n_epochs": e}
    for r, e in ((1, 100), (2, 100), (4, 100), (2, 200), (4, 200))
] + [
    {"name": "momentum-tanh-rep8-e100", **MOMENTUM_TANH, "repulsion_strength": 8.0,
     "n_epochs": 100},
    {"name": "adam-tanh-rep8-adam_alpha2-e200", **ADAM_TANH, "repulsion_strength": 8.0,
     "adam_alpha": 2.0, "n_epochs": 200},
    {"name": "adam-tanh-rep2-adam_alpha2-hn4-e100", **ADAM_TANH,
     "repulsion_strength": 2.0, "adam_alpha": 2.0, "negative_selection_range": 0.25,
     "n_epochs": 100},
]
# Initializations (on the current defaults): EVoC's label propagation
# ('default') against UMAP's recursive init and its options, and fewer
# layout epochs with each
STAGES["init"] = [
    {"name": "recursive", "init": "recursive"},
    {"name": "recursive-r2", "init": "recursive", "init_kwds": {"coarsening_ratio": 2}},
    {"name": "recursive-r3", "init": "recursive", "init_kwds": {"coarsening_ratio": 3}},
    {"name": "recursive-sqrt", "init": "recursive", "init_kwds": {"first_level": "sqrt"}},
    {"name": "recursive-t256", "init": "recursive",
     "init_kwds": {"base_init_threshold": 256}},
    {"name": "recursive-noprocrustes", "init": "recursive",
     "init_kwds": {"procrustes": False}},
    {"name": "recursive-fuzzy", "init": "recursive",
     "init_kwds": {"coarse_layout_weights": "fuzzy_union"}},
    {"name": "recursive-randomhubs", "init": "recursive",
     "init_kwds": {"hub_selection": "random"}},
    {"name": "recursive-r2-coarse25", "init": "recursive",
     "init_kwds": {"coarsening_ratio": 2, "n_embedding_epochs": 25}},
    {"name": "recursive-sqrt-r2", "init": "recursive",
     "init_kwds": {"coarsening_ratio": 2, "first_level": "sqrt"}},
    {"name": "default-e100", "n_epochs": 100},
    {"name": "recursive-e100", "init": "recursive", "n_epochs": 100},
    {"name": "recursive-e50", "init": "recursive", "n_epochs": 50},
]
DEFAULT_CONFIGS = [{"name": "default"}] + STAGES["a"] + STAGES["b"]
RESERVED = ("name", "cluster", "init", "init_kwds")


# --------------------------------------------------------------------- configs
def load_configs(spec):
    """Configs from a JSON file, a Python file defining ``CONFIGS``, or an
    inline JSON / Python-literal list of dicts."""
    if spec is None:
        configs = copy.deepcopy(DEFAULT_CONFIGS)
    elif os.path.exists(os.path.expanduser(spec)):
        path = os.path.expanduser(spec)
        if path.endswith(".py"):
            configs = runpy.run_path(path)["CONFIGS"]
        else:
            with open(path) as f:
                configs = json.load(f)
    else:
        try:
            configs = json.loads(spec)
        except json.JSONDecodeError:
            configs = ast.literal_eval(spec)
    if isinstance(configs, dict):
        configs = [configs]
    for i, config in enumerate(configs):
        config.setdefault(
            "name",
            ",".join(f"{k}={v}" for k, v in config.items() if k not in RESERVED)
            or f"config-{i}",
        )
    return configs


def split_configs(configs):
    """Configs that ``node_embedding`` (and ``cluster_embedding``) can run now,
    and ``(name, missing options)`` for the rest."""
    runnable, skipped = [], []
    for config in configs:
        layout = {k: v for k, v in config.items() if k not in RESERVED}
        cluster = config.get("cluster", {})
        missing = sorted(set(layout) - set(filter_kwargs(node_embedding, layout)))
        missing += sorted(
            "cluster." + k
            for k in set(cluster) - set(filter_kwargs(cluster_embedding, cluster))
        )
        if missing:
            skipped.append((config["name"], missing))
        else:
            runnable.append(config)
    return runnable, skipped


# --------------------------------------------------------------------- metrics
def label_scores(y, labels, ami=True):
    """ARI (and AMI) with noise as its own class, and on clustered points only."""
    clustered = labels >= 0
    out = dict(
        ari=adjusted_rand_score(y, labels),
        coverage=float(clustered.mean()),
        clusters=n_clusters(labels),
    )
    if clustered.sum() > 1:
        out["ari_clustered"] = adjusted_rand_score(y[clustered], labels[clustered])
    else:
        out["ari_clustered"] = np.nan
    if ami:
        out["ami"] = adjusted_mutual_info_score(y, labels)
        out["ami_clustered"] = (
            adjusted_mutual_info_score(y[clustered], labels[clustered])
            if clustered.sum() > 1
            else np.nan
        )
    return out


def knn_preservation(nn_inds, embedding, k=15, chunk=100_000):
    """Fraction of k-NN-graph neighbours (excluding self) that are among each
    point's ``k`` nearest neighbours (excluding self) in the embedding."""
    emb = np.ascontiguousarray(embedding, dtype=np.float32)
    _, emb_inds = parallel_tree_query(build_kdtree(emb), emb, np.int64(k + 1), False)
    n = emb.shape[0]
    found = total = 0
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        own = np.arange(start, stop)[:, None]
        e = emb_inds[start:stop]
        # Drop self (put non-self first, stably), keep k
        order = np.argsort(e == own, axis=1, kind="stable")
        e = np.take_along_axis(e, order, axis=1)[:, :k]
        g = nn_inds[start:stop]
        valid = (g >= 0) & (g != own)
        hit = (g[:, :, None] == e[:, None, :]).any(axis=2) & valid
        found += int(hit.sum())
        total += int(valid.sum())
    return found / max(total, 1)


def silhouette(embedding, labels, sample_size=10_000):
    clustered = labels >= 0
    if n_clusters(labels) < 2 or clustered.sum() < 3:
        return np.nan
    return float(
        silhouette_score(
            embedding[clustered],
            labels[clustered],
            sample_size=min(sample_size, int(clustered.sum())),
            random_state=0,
        )
    )


def evaluate(y, embedding, layers, nn_inds):
    best_by_class_count = closest_layer(y, layers)
    aris = [adjusted_rand_score(y, l) for l in layers]
    best = int(np.argmax(aris))
    closest = label_scores(y, layers[best_by_class_count])
    best_scores = (
        closest if best == best_by_class_count else label_scores(y, layers[best])
    )
    return dict(
        n_layers=len(layers),
        layer_clusters=[n_clusters(l) for l in layers],
        closest_layer=int(best_by_class_count),
        closest=closest,
        best_layer=best,
        best=best_scores,
        knn_preserved=knn_preservation(nn_inds, embedding),
        silhouette=silhouette(embedding, layers[best_by_class_count]),
    )


def seed_agreement(per_seed_layers, y):
    """ARI between seeds: each seed's closest-to-class-count layer against the
    other seed's layer with the closest number of clusters."""
    scores = []
    for i, layers_i in enumerate(per_seed_layers):
        target = layers_i[closest_layer(y, layers_i)]
        for j, layers_j in enumerate(per_seed_layers):
            if i != j:
                scores.append(
                    adjusted_rand_score(target, layers_j[closest_layer(target, layers_j)])
                )
    return scores


# ------------------------------------------------------------------------ main
def init_for(prep, rs_state, params, config, X, cache, default_init_time):
    """The initialization and the random state after it for ``config``: the
    shared label-propagation init unless the config sets ``"init"`` (and
    ``"init_kwds"``), which is then computed from the state before the init
    (as ``evoc_clusters`` would) and cached per seed."""
    method = config.get("init", params.get("node_embedding_init", "label_prop"))
    kwds = config.get("init_kwds", {})
    if method == params.get("node_embedding_init", "label_prop") and not kwds:
        return prep["init"], rs_state, default_init_time
    key = (method, json.dumps(kwds, sort_keys=True))
    if key not in cache:
        random_state = np.random.RandomState()
        random_state.set_state(prep["state_before_init"])
        start = time.perf_counter()
        init = compute_init(
            prep["graph"], X, prep["n_components"], random_state, params,
            method=method, init_kwds=kwds,
        )
        cache[key] = (init, random_state.get_state(), time.perf_counter() - start)
    return cache[key]


def run_layout(prep, rs_state, params, config, X=None, cache=None, default_init_time=np.nan):
    init, rs_state, init_time = (
        (prep["init"], rs_state, default_init_time)
        if X is None
        else init_for(prep, rs_state, params, config, X, cache, default_init_time)
    )
    random_state = np.random.RandomState()
    random_state.set_state(rs_state)
    kwargs = embedding_kwargs(
        prep["n_components"], None if init is None else init.copy(), random_state, params
    )
    kwargs.update({k: v for k, v in config.items() if k not in RESERVED})
    start = time.perf_counter()
    embedding = node_embedding(prep["graph"], **filter_kwargs(node_embedding, kwargs))
    layout_time = time.perf_counter() - start
    cluster_args = clustering_kwargs(params)
    cluster_args.update(config.get("cluster", {}))
    start = time.perf_counter()
    layers, _, persistence = cluster_embedding(embedding, **cluster_args)[:3]
    cluster_time = time.perf_counter() - start
    return dict(
        embedding=embedding,
        layers=layers,
        persistence=persistence,
        init=init,
        init_time=init_time,
        layout_time=layout_time,
        cluster_time=cluster_time,
    )


def init_quality(y, init, params):
    """Clustering quality of the initialization itself (before the layout)."""
    if init is None:
        return None
    layers = cluster_embedding(np.ascontiguousarray(init), **clustering_kwargs(params))[0]
    return label_scores(y, layers[closest_layer(y, layers)], ami=True)


def prepare(X, seed, params, recorder=None):
    random_state = np.random.RandomState(seed)
    prep = build_graph_and_init(X, random_state, params, recorder or StageRecorder())
    return prep, random_state.get_state()


def bench_dataset(spec, args, params, configs):
    name = dataset_name(spec)
    X, y = load_dataset(spec, args.data_dir, args.max_rows, args.order)
    print(f"{name}: {X.shape} {X.dtype}, {n_clusters(y)} classes", flush=True)
    if not args.no_warmup:
        start = time.perf_counter()
        rows = np.random.RandomState(12345).choice(
            X.shape[0], min(3000, X.shape[0]), replace=False
        )
        Xw = np.ascontiguousarray(X[rows])
        prep, state = prepare(Xw, 12345, params)
        cache = {}
        for config in configs:
            run_layout(prep, state, params, config, Xw, cache)
        print(f"  warm-up {time.perf_counter() - start:.1f}s", flush=True)

    runs, prep_rows = [], []
    layers_by_config = {c["name"]: [] for c in configs}
    for seed in range(args.seeds):
        recorder = StageRecorder()
        prep, state = prepare(X, seed, params, recorder)
        prep_rows.append(recorder.times)
        cache = {}
        for config in configs:
            out = run_layout(
                prep, state, params, config, X, cache,
                recorder.times.get("label_propagation_init", np.nan),
            )
            embedding, layers = out["embedding"], out["layers"]
            layout_time, cluster_time = out["layout_time"], out["cluster_time"]
            metrics = evaluate(y, embedding, layers, prep["nn_inds"])
            auto = int(np.argmax(out["persistence"])) if len(layers) > 1 else 0
            metrics["auto_layer"] = auto
            metrics["auto"] = label_scores(y, layers[auto])
            metrics["init_time"] = out["init_time"]
            metrics["graph_time"] = sum(
                recorder.times.get(k, 0.0) for k in ("knn_graph", "neighbor_graph_matrix")
            )
            if args.init_quality:
                metrics["init_quality"] = init_quality(y, out["init"], params)
            layers_by_config[config["name"]].append(layers)
            runs.append(
                dict(
                    dataset=name,
                    spec=spec,
                    seed=seed,
                    n=X.shape[0],
                    n_classes=n_clusters(y),
                    order=args.order,
                    config=config["name"],
                    params={k: v for k, v in config.items() if k != "name"},
                    layout_time=layout_time,
                    cluster_time=cluster_time,
                    **metrics,
                )
            )
            c, b = metrics["closest"], metrics["best"]
            print(
                f"  seed {seed} {config['name']}: layout {layout_time:.2f}s, "
                f"ARI {c['ari']:.3f} (best {b['ari']:.3f}), "
                f"clustered ARI {c['ari_clustered']:.3f} @ {c['coverage']:.2f}, "
                f"kNN {metrics['knn_preserved']:.3f}",
                flush=True,
            )
    agreement = {
        cname: seed_agreement(layers, y) for cname, layers in layers_by_config.items()
    }
    prep_times = {s: [t[s] for t in prep_rows] for s in prep_rows[0]}
    return runs, agreement, prep_times


def summary_rows(runs, agreement):
    groups = {}
    for run in runs:
        groups.setdefault((run["dataset"], run["config"]), []).append(run)
    quality, other = [], []
    for (name, cname), rs in groups.items():
        def ms(get, fmt="{:.3f}"):
            return mean_std([get(r) for r in rs], fmt)

        quality.append(
            [
                name,
                cname,
                " / ".join(str(r["closest"]["clusters"]) for r in rs),
                ms(lambda r: r["closest"]["ari"]),
                ms(lambda r: r["closest"]["ami"]),
                ms(lambda r: r["closest"]["ari_clustered"]),
                ms(lambda r: r["closest"]["ami_clustered"]),
                ms(lambda r: r["closest"]["coverage"]),
                " / ".join(str(r["best"]["clusters"]) for r in rs),
                ms(lambda r: r["best"]["ari"]),
                ms(lambda r: r["best"]["ami"]),
                ms(lambda r: r["best"]["ari_clustered"]),
                ms(lambda r: r["best"]["ami_clustered"]),
                ms(lambda r: r["best"]["coverage"]),
            ]
        )
        scores = agreement.get((name, cname), [])
        other.append(
            [
                name,
                cname,
                ms(lambda r: r["n_layers"], "{:.1f}"),
                " / ".join(
                    ",".join(str(c) for c in r["layer_clusters"]) for r in rs
                ),
                mean_std(scores) if scores else "",
                ms(lambda r: r["knn_preserved"]),
                ms(lambda r: r["silhouette"]),
                ms(lambda r: r["layout_time"], "{:.2f}"),
                ms(lambda r: r["cluster_time"], "{:.2f}"),
            ]
        )
    return quality, other


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(parser, ["mnist", "fashion"])
    parser.add_argument(
        "--configs",
        default=None,
        help="JSON file, Python file defining CONFIGS, or inline JSON / Python "
        "list of dicts (default: the built-in grid)",
    )
    parser.add_argument("--names", nargs="*", default=None, help="only these configs")
    parser.add_argument(
        "--init-quality",
        action="store_true",
        help="also cluster each initialization before the layout and score it",
    )
    parser.add_argument(
        "--node-embedding-dim",
        type=int,
        default=None,
        help="embedding dimension (default: evoc_clusters' rule, 4 for n_neighbors=15)",
    )
    parser.add_argument(
        "--stage",
        nargs="*",
        default=None,
        choices=sorted(STAGES),
        help="run these staged grids (plus 'default') instead of the built-in grid",
    )
    parser.add_argument(
        "--legacy-base",
        action="store_true",
        help="apply configs on top of EVoC's layout before its current defaults "
        "(momentum, clip, strength 1, 50 epochs, 'distance' persistence "
        "weighting), as the staged grids in results/layout_eval.md were run",
    )
    args = parser.parse_args()
    if args.n_threads:
        numba.set_num_threads(args.n_threads)
    params = evoc_defaults(legacy=args.legacy_base)
    if args.node_embedding_dim:
        params["node_embedding_dim"] = args.node_embedding_dim

    if args.stage:
        configs = [{"name": "default"}] + [
            c for stage in args.stage for c in copy.deepcopy(STAGES[stage])
        ]
        if args.configs:
            configs += load_configs(args.configs)
        # Stages may share configs; run each name once
        unique = {}
        for config in configs:
            unique.setdefault(config["name"], config)
        configs = list(unique.values())
    else:
        configs = load_configs(args.configs)
    if args.names:
        configs = [c for c in configs if c["name"] in args.names]
    configs, skipped = split_configs(configs)
    print(
        f"numba threads: {numba.get_num_threads()}, seeds: {args.seeds}, "
        f"git: {git_revision()}\n"
        f"running {len(configs)} configs: {', '.join(c['name'] for c in configs)}\n"
        f"skipping {len(skipped)} (options node_embedding doesn't accept yet)",
        flush=True,
    )

    runs, agreement, prep_rows = [], {}, []
    for spec in args.datasets:
        r, a, prep_times = bench_dataset(spec, args, params, configs)
        runs += r
        agreement.update({(dataset_name(spec), c): s for c, s in a.items()})
        prep_rows.append(
            [dataset_name(spec)]
            + [mean_std(prep_times[s], "{:.2f}") for s in prep_times]
        )

    quality, other = summary_rows(runs, agreement)
    table(
        "Shared stages per seed (s)",
        ["data", "knn_graph", "neighbor_graph_matrix", "label_propagation_init"],
        prep_rows,
    )
    table(
        "Agreement with labels: the layer closest to the class count and the best "
        "layer (highest ARI); 'all' counts noise as a class, 'clust.' uses "
        "clustered points only",
        [
            "data", "config",
            "closest: clusters", "ARI all", "AMI all", "ARI clust.", "AMI clust.", "coverage",
            "best: clusters", "ARI all", "AMI all", "ARI clust.", "AMI clust.", "coverage",
        ],
        quality,
    )
    table(
        "Structure, stability and cost: ARI between seeds; k-NN graph neighbours "
        "preserved in the embedding (k=15); silhouette of the closest layer on "
        "non-noise points (≤10k sample)",
        [
            "data", "config", "layers", "clusters per layer (per seed)",
            "ARI between seeds", "kNN preserved", "silhouette",
            "layout (s)", "cluster (s)",
        ],
        other,
    )
    if skipped:
        table(
            "Skipped configs (node_embedding doesn't accept these options yet)",
            ["config", "missing options"],
            [[name, ", ".join(missing)] for name, missing in skipped],
        )
    if args.json:
        write_json(
            args.json,
            dict(
                meta=run_metadata(args),
                params=params,
                configs=configs,
                skipped=[dict(name=n, missing=m) for n, m in skipped],
                runs=runs,
                seed_agreement=[
                    dict(dataset=d, config=c, ari=s) for (d, c), s in agreement.items()
                ],
            ),
        )


if __name__ == "__main__":
    main()
