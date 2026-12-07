"""Compare plain and SQ8 progressive float kNN builds (knn_graph).

Each (round, dataset, config) runs in a fresh subprocess, interleaving the
configs within every round, and reports the forest, NN-descent and total
knn_graph times, recall@15 against brute force on 1,000 rows (tie-aware: a
found neighbour counts if it is at least as similar as the true 15th), and
the process's peak RSS (with the RSS before the build, so the build's own
high-water mark can be read off).

    python benchmarks/progressive_build_bench.py --datasets mnist big \\
        npy:~/.cache/evoc_bench/embeddings/cifar100_evoc_bench_X.npy \\
        --configs plain prog --rounds 3 --threads 8 --jsonl out.jsonl

Configs: ``plain`` (progressive_build=False), ``prog`` (progressive_build=True,
SQ8 trees), ``prog_float_trees`` (progressive_build=True, tree_codes=False:
float trees, projected at 1024+ features), ``prog_count_switch`` (``prog``
leaving the codes on the update count alone, as upstream does). ``big`` is MNIST + Fashion-MNIST
(140k x 784). Check the machine's load first: timings of separate
invocations drift by +-10%.
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    "plain": dict(progressive_build=False),
    "prog": dict(progressive_build=True),
    "prog_float_trees": dict(progressive_build=True, tree_codes=False),
    # Upstream's switch rule: leave the codes on the update count alone
    "prog_count_switch": dict(progressive_build=True),
}


def _rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def load(spec, data_dir):
    sys.path.insert(0, HERE)
    from fit_stage_bench import load_dataset

    if spec == "big":
        X1, _ = load_dataset("mnist", data_dir)
        X2, _ = load_dataset("fashion", data_dir)
        return np.vstack([X1, X2]).astype(np.float32)
    if spec.startswith("npy:"):
        return np.load(os.path.expanduser(spec.split(":")[1])).astype(np.float32)
    return load_dataset(spec, data_dir)[0].astype(np.float32)


def run_one(spec, config, seed, threads, data_dir, k=15):
    import numba

    numba.set_num_threads(threads)
    import evoc.knn_graph as kg

    phases = {"forest": 0.0, "nnd": 0.0, "codes": 0.0}

    def wrap(name, key):
        original = getattr(kg, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            phases[key] += time.perf_counter() - start
            return result

        setattr(kg, name, timed)

    wrap("make_forest", "forest")
    wrap("nn_descent", "nnd")
    wrap("sq8_build_codes", "codes")
    if config == "prog_count_switch":
        import evoc.progressive_build as pb

        pb.SWITCH_ON_IMPROVEMENT = False
    X = load(spec, data_dir)
    kwargs = CONFIGS[config]
    kg.knn_graph(X[:3000], n_neighbors=k, random_state=0, **kwargs)  # compile / load cache
    for key in phases:
        phases[key] = 0.0
    rss_before = _rss()
    start = time.perf_counter()
    indices, _ = kg.knn_graph(X, n_neighbors=k, random_state=seed, **kwargs)
    total = time.perf_counter() - start
    peak = _rss()

    rows = np.random.RandomState(0).choice(X.shape[0], 1000, replace=False)
    unit = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    sims = unit[rows] @ unit.T
    kth = np.sort(sims, axis=1)[:, -k][:, None]
    found = np.take_along_axis(sims, indices[rows].astype(np.int64), axis=1)
    recall = float(np.mean(found >= kth - 1e-6))
    return dict(
        dataset=spec, config=config, seed=seed, threads=threads, n=int(X.shape[0]),
        dim=int(X.shape[1]), total=total, forest=phases["forest"], nnd=phases["nnd"],
        codes=phases["codes"], recall=recall, peak_rss_mb=peak / 2**20,
        rss_before_mb=rss_before / 2**20,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["mnist", "big"])
    parser.add_argument("--configs", nargs="+", default=["plain", "prog"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--data-dir", default=os.path.expanduser("~/.cache/evoc_bench"))
    parser.add_argument("--jsonl", default=None)
    parser.add_argument("--one", nargs=3, metavar=("DATASET", "CONFIG", "SEED"))
    args = parser.parse_args()
    if args.one:
        spec, config, seed = args.one
        print(json.dumps(run_one(spec, config, int(seed), args.threads, args.data_dir)))
        return
    results = []
    out = open(args.jsonl, "a") if args.jsonl else None
    for spec in args.datasets:
        for r in range(args.rounds):
            for config in args.configs:
                line = subprocess.run(
                    [sys.executable, __file__, "--one", spec, config, str(r),
                     "--threads", str(args.threads), "--data-dir", args.data_dir],
                    capture_output=True, text=True, check=True,
                ).stdout.strip().splitlines()[-1]
                result = json.loads(line)
                results.append(result)
                if out:
                    out.write(line + "\n")
                    out.flush()
                print(
                    f"{spec[-28:]:28s} {config:16s} r{r} total {result['total']:.3f} "
                    f"nnd {result['nnd']:.3f} forest {result['forest']:.3f} "
                    f"recall {result['recall']:.4f} peak {result['peak_rss_mb']:.0f} MB",
                    flush=True,
                )
    print("\nmedians")
    for spec in args.datasets:
        for config in args.configs:
            rows = [x for x in results if x["dataset"] == spec and x["config"] == config]
            med = {key: np.median([x[key] for x in rows]) for key in
                   ("total", "nnd", "forest", "recall", "peak_rss_mb", "rss_before_mb")}
            print(
                f"{spec[-28:]:28s} {config:16s} total {med['total']:.3f} nnd {med['nnd']:.3f} "
                f"forest {med['forest']:.3f} recall {med['recall']:.4f} "
                f"peak {med['peak_rss_mb']:.0f} MB (before {med['rss_before_mb']:.0f})"
            )


if __name__ == "__main__":
    main()
