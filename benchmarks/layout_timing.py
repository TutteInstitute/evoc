"""Time ``node_embedding`` layouts, e.g. with and without the lookup table.

The k-NN graph and label-propagation initialisation are built once per
dataset (as ``evoc_clusters`` does); each config then runs ``--repeats`` times
from the same initialisation and random state, and the median wall time is
reported for each thread count. Run it on an otherwise idle machine.

Usage::

    python benchmarks/layout_timing.py [--datasets mnist fashion] \\
        [--threads 12 1] [--repeats 5] [--epochs 50 200] [--configs '<json list>']
"""
import argparse
import json
import os
import sys
import time

import numba
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_stage_bench import (  # noqa: E402
    build_graph_and_init,
    dataset_name,
    embedding_kwargs,
    evoc_defaults,
    filter_kwargs,
    git_revision,
    load_dataset,
)
from predict_update_bench import table  # noqa: E402

from evoc.node_embedding import node_embedding  # noqa: E402

DEFAULT_CONFIGS = [
    {"name": "default"},
    {"name": "momentum-clip-rep8", "repulsion_strength": 8.0},
    {"name": "momentum-tanh-rep1", "gradient_cap": "tanh"},
    {"name": "momentum-tanh-rep1-lut", "gradient_cap": "tanh", "use_lookup_table": True},
    {"name": "momentum-tanh-rep8", "gradient_cap": "tanh", "repulsion_strength": 8.0},
    {"name": "momentum-tanh-rep8-lut", "gradient_cap": "tanh", "repulsion_strength": 8.0,
     "use_lookup_table": True},
    {"name": "adam-clip-rep1", "optimizer": "adam"},
    {"name": "adam-tanh-rep1", "optimizer": "adam", "gradient_cap": "tanh"},
    {"name": "adam-tanh-rep1-lut", "optimizer": "adam", "gradient_cap": "tanh",
     "use_lookup_table": True},
    {"name": "adam-tanh-rep8", "optimizer": "adam", "gradient_cap": "tanh",
     "repulsion_strength": 8.0},
    {"name": "adam-tanh-rep8-lut", "optimizer": "adam", "gradient_cap": "tanh",
     "repulsion_strength": 8.0, "use_lookup_table": True},
    {"name": "adam-tanh-rep8-hn0.25", "optimizer": "adam", "gradient_cap": "tanh",
     "repulsion_strength": 8.0, "negative_selection_range": 0.25},
    {"name": "adam-tanh-rep8-hn0.25-excl", "optimizer": "adam", "gradient_cap": "tanh",
     "repulsion_strength": 8.0, "negative_selection_range": 0.25,
     "exclude_graph_neighbors": True},
]


def time_layout(prep, params, config, n_epochs, repeats):
    times = []
    for _ in range(repeats):
        kwargs = embedding_kwargs(
            prep["n_components"], prep["init"].copy(), np.random.RandomState(0), params
        )
        kwargs["n_epochs"] = n_epochs
        kwargs.update({k: v for k, v in config.items() if k != "name"})
        start = time.perf_counter()
        node_embedding(prep["graph"], **filter_kwargs(node_embedding, kwargs))
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["mnist", "fashion"])
    parser.add_argument("--threads", nargs="+", type=int, default=[numba.get_num_threads(), 1])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--epochs", nargs="+", type=int, default=[50])
    parser.add_argument("--configs", default=None, help="inline JSON list of configs")
    parser.add_argument("--data-dir", default="~/.cache/evoc_bench")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument(
        "--legacy-base",
        action="store_true",
        help="apply configs on top of EVoC's layout before its current defaults "
        "(momentum, clip, strength 1, 50 epochs, 'distance' persistence "
        "weighting), as the staged grids in results/layout_eval.md were run",
    )
    args = parser.parse_args()
    configs = json.loads(args.configs) if args.configs else DEFAULT_CONFIGS
    params = evoc_defaults(legacy=args.legacy_base)
    print(f"git: {git_revision()}, repeats: {args.repeats}", flush=True)

    rows, results = [], []
    for spec in args.datasets:
        X, _ = load_dataset(spec, args.data_dir, args.max_rows, "shuffled")
        prep = build_graph_and_init(X, np.random.RandomState(0), params)
        for config in configs:  # JIT warm-up
            time_layout(prep, params, config, 2, 1)
        for n_epochs in args.epochs:
            for config in configs:
                row = [dataset_name(spec), n_epochs, config["name"]]
                for threads in args.threads:
                    numba.set_num_threads(threads)
                    t = time_layout(prep, params, config, n_epochs, args.repeats)
                    row.append(f"{t:.3f}")
                    results.append(
                        dict(dataset=dataset_name(spec), n_epochs=n_epochs,
                             config=config["name"], threads=threads, seconds=t)
                    )
                numba.set_num_threads(args.threads[0])
                print("  ", " ".join(map(str, row)), flush=True)
                rows.append(row)
    table(
        "Median layout time (s)",
        ["data", "epochs", "config"] + [f"{t} threads" for t in args.threads],
        rows,
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
