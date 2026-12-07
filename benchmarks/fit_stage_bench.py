"""Per-stage timings and quality of an EVoC fit.

Runs the stages of ``evoc.clustering.evoc_clusters`` by hand, with the same
arguments it uses (defaults are read from its signature), and times each one:

* ``knn_graph`` (NN-descent k-NN graph),
* ``neighbor_graph_matrix`` (fuzzy graph),
* ``label_propagation_init`` (initial node embedding),
* ``node_embedding`` (layout optimisation),
* ``cluster_embedding`` (cluster layers),
* ``find_duplicates`` (which ``EVoC.fit`` always runs; tiny).

It also reports k-NN recall of the ``knn_graph`` output against brute force on
2,000 sampled rows (tie-aware), the peak RSS of each stage (needs ``psutil``;
sampled every 5 ms from a separate process) and of the whole process, and the
ARI / AMI with the true labels of the cluster layer whose number of clusters is
closest to the number of classes (noise counts as its own class). RSS numbers
are absolute and the process high-water mark carries over between datasets, so
for memory comparisons run one dataset per invocation.

Datasets: ``mnist``, ``fashion``, ``mnist-int8``, ``mnist-uint8`` (and the
``fashion-*`` variants) use all 70,000 train + test rows; ``npy:<X.npy>:<y.npy>``
loads a cached embedding set (see ``benchmarks/README.md`` for how to make one).
Rows are shuffled with a fixed seed (``--order shuffled``) or sorted by class
label (``--order sorted``) after subsampling to ``--max-rows``.

Results print as markdown tables (mean ± std over seeds); ``--json`` writes
every run, and ``--baseline`` prints the change against an earlier ``--json``.

Usage::

    python benchmarks/fit_stage_bench.py \\
        [--datasets mnist fashion mnist-int8 mnist-uint8 npy:X.npy:y.npy] \\
        [--seeds 3] [--order shuffled|sorted] [--n-threads 8] \\
        [--max-rows 10000] [--json out.json] [--baseline base.json]
"""
import argparse
import datetime
import inspect
import json
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import contextmanager

import numba
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_update_bench import (  # noqa: E402
    brute_force_kth,
    closest_layer,
    load,
    mean_std,
    n_clusters,
    table,
    tie_aware_recall,
)

from evoc.clustering import (  # noqa: E402
    LEGACY_N_EPOCHS,
    LEGACY_NODE_EMBEDDING_KWDS,
    check_node_embedding_kwds,
    cluster_embedding,
    evoc_clusters,
)
from evoc.clustering_utilities import find_duplicates  # noqa: E402
from evoc.graph_construction import neighbor_graph_matrix  # noqa: E402
from evoc.knn_graph import knn_graph  # noqa: E402
from evoc.label_propagation import label_propagation_init  # noqa: E402
from evoc.recursive_init import recursive_init  # noqa: E402
from evoc.node_embedding import node_embedding  # noqa: E402

STAGES = [
    "knn_graph",
    "neighbor_graph_matrix",
    "label_propagation_init",
    "node_embedding",
    "cluster_embedding",
    "find_duplicates",
]


# ------------------------------------------------------------------------ data
def dataset_name(spec):
    if spec.startswith("npy:"):
        return os.path.splitext(os.path.basename(spec[4:].rsplit(":", 1)[0]))[0]
    return spec


def load_dataset(spec, data_dir, max_rows=None, order="shuffled", data_seed=0):
    """Return ``(X, y)`` for a dataset spec, subsampled to ``max_rows`` and in
    the requested row order. Float data comes back as float32."""
    if spec.startswith("npy:"):
        try:
            path_x, path_y = spec[4:].rsplit(":", 1)
        except ValueError:
            raise SystemExit(f"Expected npy:<path_X>:<path_y>, got {spec!r}")
        X = np.load(os.path.expanduser(path_x))
        y = np.load(os.path.expanduser(path_y), allow_pickle=True)
    else:
        X, y, Q, yq = load(spec, data_dir)
        X, y = np.vstack([X, Q]), np.concatenate([y, yq])
    if X.shape[0] != y.shape[0]:
        raise SystemExit(f"{spec}: {X.shape[0]} rows but {y.shape[0]} labels")
    if X.dtype not in (np.int8, np.uint8):
        X = X.astype(np.float32, copy=False)
    y = np.unique(y, return_inverse=True)[1].astype(np.int64)  # any labels -> 0..k-1
    rows = np.random.RandomState(data_seed).permutation(X.shape[0])
    if max_rows:
        rows = rows[:max_rows]
    if order == "sorted":
        rows = rows[np.argsort(y[rows], kind="stable")]
    return np.ascontiguousarray(X[rows]), y[rows]


# ---------------------------------------------------------------------- memory
_SAMPLER = r"""
import os, sys, threading, time, psutil
proc = psutil.Process(int(sys.argv[1]))
peak = 0
lock = threading.Lock()
def marks():
    global peak
    for _ in sys.stdin:
        with lock:
            print(peak, flush=True)
            peak = proc.memory_info().rss
    os._exit(0)  # stdin closed: the benchmark is done
threading.Thread(target=marks, daemon=True).start()
while True:
    try:
        rss = proc.memory_info().rss
    except psutil.Error:
        break
    with lock:
        peak = max(peak, rss)
    time.sleep(0.005)
"""


class RSSMonitor:
    """Peak RSS between ``mark()`` calls, sampled from a child process (numba
    code holds the GIL, so an in-process thread would miss the peaks).
    ``available`` is False if psutil isn't installed."""

    def __init__(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.proc = None
            return
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _SAMPLER, str(os.getpid())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.05)

    @property
    def available(self):
        return self.proc is not None

    def mark(self):
        """Peak RSS (bytes) since the last mark; resets the peak."""
        if self.proc is None:
            return None
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()
        return int(self.proc.stdout.readline())

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def current_rss():
    """Current RSS in bytes, or None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss


def process_peak_rss():
    """Process high-water RSS in bytes (ru_maxrss is bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class StageRecorder:
    def __init__(self, monitor=None):
        self.monitor = monitor
        self.times = {}
        self.peak_rss = {}

    @contextmanager
    def __call__(self, stage):
        if self.monitor is not None:
            self.monitor.mark()
        start = time.perf_counter()
        yield
        self.times[stage] = self.times.get(stage, 0.0) + time.perf_counter() - start
        if self.monitor is not None and self.monitor.available:
            self.peak_rss[stage] = max(self.peak_rss.get(stage, 0), self.monitor.mark())


@contextmanager
def _null_stage(stage):
    yield


# ---------------------------------------------------------------------- stages
def evoc_defaults(legacy=False):
    """Default arguments of ``evoc_clusters`` (so the stages track its defaults).
    With ``legacy``, the layout and layer selection EVoC used before its
    Adam / tanh / strength-4 defaults (momentum, 50 epochs, 'distance')."""
    params = {
        name: p.default
        for name, p in inspect.signature(evoc_clusters).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    if legacy:
        params.update(
            n_epochs=LEGACY_N_EPOCHS,
            node_embedding_kwds=dict(LEGACY_NODE_EMBEDDING_KWDS),
            persistence_weighting="distance",
        )
    return params


def filter_kwargs(fn, kwargs):
    """The subset of ``kwargs`` that ``fn`` accepts."""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_graph_and_init(X, random_state, params, stage=_null_stage):
    """The ``knn_graph``, ``neighbor_graph_matrix`` and ``label_propagation_init``
    stages of ``evoc_clusters``. Returns a dict with ``nn_inds``, ``nn_dists``,
    ``graph``, ``init`` and ``n_components``."""
    p = params
    with stage("knn_graph"):
        nn_inds, nn_dists = knn_graph(
            X, n_neighbors=p["n_neighbors"], random_state=random_state
        )
    with stage("neighbor_graph_matrix"):
        graph = neighbor_graph_matrix(
            p["neighbor_scale"] * p["n_neighbors"],
            nn_inds,
            nn_dists,
            p["symmetrize_graph"],
        )
    n_components = p["node_embedding_dim"] or min(max(p["n_neighbors"] // 4, 4), 15)
    state_before_init = random_state.get_state()
    # The stage keeps its name whichever initialization runs
    with stage("label_propagation_init"):
        init = compute_init(graph, X, n_components, random_state, p)
    return dict(
        nn_inds=nn_inds,
        nn_dists=nn_dists,
        graph=graph,
        init=init,
        n_components=n_components,
        state_before_init=state_before_init,
    )


def compute_init(graph, X, n_components, random_state, params, method=None, init_kwds=None):
    """The node-embedding initialization ``evoc_clusters`` computes:
    ``method`` (default ``params["node_embedding_init"]``) is 'label_prop',
    'recursive' or None."""
    p = params
    method = p.get("node_embedding_init", "label_prop") if method is None else method
    if method == "label_prop":
        return label_propagation_init(
            graph,
            n_components=n_components,
            approx_n_parts=np.clip(int(8 * np.sqrt(X.shape[0])), 256, 16384),
            random_scale=0.1,
            scaling=0.5,
            noise_level=p["noise_level"],
            random_state=random_state,
            data=X,
            n_label_prop_iter=p["n_label_prop_iter"],
        )
    if method == "recursive":
        kwds = dict(p.get("node_embedding_init_kwds") or {})
        kwds.update(init_kwds or {})
        return recursive_init(
            graph, X, n_components, random_state, noise_level=p["noise_level"], **kwds
        )
    return None


def embedding_kwargs(n_components, init, random_state, params):
    """The keyword arguments ``evoc_clusters`` passes to ``node_embedding``."""
    return dict(
        n_components=n_components,
        n_epochs=params["n_epochs"],
        initial_embedding=init,
        negative_sample_rate=1.0,
        noise_level=params["noise_level"],
        random_state=random_state,
        verbose=False,
        reproducible_flag=params["reproducible_flag"],
        initial_alpha=0.1,
        **check_node_embedding_kwds(params.get("node_embedding_kwds")),
    )


def clustering_kwargs(params):
    """The keyword arguments ``evoc_clusters`` passes to ``cluster_embedding``."""
    return dict(
        approx_n_clusters=params["approx_n_clusters"],
        min_samples=params["min_samples"],
        base_min_cluster_size=params["base_min_cluster_size"],
        base_n_clusters=params["base_n_clusters"],
        reproducible_flag=params["reproducible_flag"],
        min_similarity_threshold=params["min_similarity_threshold"],
        max_layers=params["max_layers"],
        **(
            {"persistence_weighting": params["persistence_weighting"]}
            if "persistence_weighting" in params
            else {}
        ),
    )


def run_stages(X, seed, params, stage=_null_stage):
    random_state = np.random.RandomState(seed)
    prep = build_graph_and_init(X, random_state, params, stage)
    with stage("node_embedding"):
        embedding = node_embedding(
            prep["graph"],
            **filter_kwargs(
                node_embedding,
                embedding_kwargs(
                    prep["n_components"], prep["init"], random_state, params
                ),
            ),
        )
    with stage("cluster_embedding"):
        layers, strengths, persistence, _, _ = cluster_embedding(
            embedding, **clustering_kwargs(params)
        )
    with stage("find_duplicates"):
        find_duplicates(prep["nn_inds"], prep["nn_dists"])
    prep.update(embedding=embedding, layers=layers, persistence=persistence)
    return prep


def warm_up(X, params, n_rows=3000):
    """Run every stage once on a small subsample so JIT compilation (or loading
    numba's cache) isn't counted in the timings."""
    rows = np.random.RandomState(12345).choice(
        X.shape[0], min(n_rows, X.shape[0]), replace=False
    )
    return run_stages(np.ascontiguousarray(X[rows]), 12345, params)


# ------------------------------------------------------------------- reporting
def git_revision():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=here, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ":/evoc"],
            cwd=here, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(args):
    return dict(
        script=os.path.basename(sys.argv[0]),
        argv=sys.argv[1:],
        args=vars(args),
        git=git_revision(),
        time=datetime.datetime.now().isoformat(timespec="seconds"),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        numba_threads=numba.get_num_threads(),
        cpu_count=os.cpu_count(),
    )


def write_json(path, payload):
    with open(os.path.expanduser(path), "w") as f:
        json.dump(payload, f, indent=1, default=_json_default)
    print(f"Wrote {path}", flush=True)


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def mb(nbytes):
    return None if nbytes is None else nbytes / 2**20


def add_common_args(parser, default_datasets):
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=default_datasets,
        help="mnist, fashion, mnist-int8, mnist-uint8 (and fashion-*), or "
        "npy:<path_X>:<path_y> for a cached embedding set",
    )
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (0..N-1)")
    parser.add_argument("--order", choices=["shuffled", "sorted"], default="shuffled")
    parser.add_argument("--n-threads", type=int, default=None, help="numba threads")
    parser.add_argument("--max-rows", type=int, default=None, help="subsample rows")
    parser.add_argument("--data-dir", default="~/.cache/evoc_bench")
    parser.add_argument("--json", default=None, help="write all results here")
    parser.add_argument(
        "--no-warmup", action="store_true", help="don't JIT-warm on a subsample first"
    )


# ------------------------------------------------------------------------ main
def bench_dataset(spec, args, params, monitor):
    name = dataset_name(spec)
    X, y = load_dataset(spec, args.data_dir, args.max_rows, args.order)
    print(
        f"{name}: {X.shape} {X.dtype}, {n_clusters(y)} classes, order={args.order}",
        flush=True,
    )
    if not args.no_warmup:
        t = time.perf_counter()
        warm_up(X, params)
        print(f"  warm-up {time.perf_counter() - t:.1f}s", flush=True)
    runs = []
    for seed in range(args.seeds):
        recorder = StageRecorder(monitor)
        rss_before = current_rss()
        result = run_stages(X, seed, params, recorder)
        peak = process_peak_rss()

        rows = np.random.RandomState(seed).choice(
            X.shape[0], min(2000, X.shape[0]), replace=False
        )
        k = result["nn_dists"].shape[1]
        kth = brute_force_kth(X, X[rows], k)
        recall = tie_aware_recall(result["nn_dists"][rows], kth)

        layers = result["layers"]
        best = closest_layer(y, layers)
        labels = layers[best]
        run = dict(
            dataset=name,
            spec=spec,
            seed=seed,
            n=X.shape[0],
            dim=X.shape[1],
            dtype=str(X.dtype),
            order=args.order,
            n_threads=numba.get_num_threads(),
            n_classes=n_clusters(y),
            times=recorder.times,
            total_time=sum(recorder.times.values()),
            stage_peak_rss_mb={s: mb(v) for s, v in recorder.peak_rss.items()},
            rss_before_fit_mb=mb(rss_before),
            process_peak_rss_mb=mb(peak),
            knn_recall=recall,
            n_layers=len(layers),
            layer_clusters=[n_clusters(l) for l in layers],
            closest_layer=int(best),
            closest_clusters=n_clusters(labels),
            noise_fraction=float(np.mean(labels < 0)),
            ari=adjusted_rand_score(y, labels),
            ami=adjusted_mutual_info_score(y, labels),
        )
        runs.append(run)
        print(
            f"  seed {seed}: total {run['total_time']:.2f}s, recall {recall:.4f}, "
            f"ARI {run['ari']:.3f}, AMI {run['ami']:.3f}, "
            f"layers {run['layer_clusters']}",
            flush=True,
        )
    return runs


def summarise(runs):
    """Group runs by dataset (keeping order) and return the table rows."""
    groups = {}
    for run in runs:
        groups.setdefault(run["dataset"], []).append(run)
    time_rows, quality_rows, memory_rows = [], [], []
    for name, rs in groups.items():
        first = rs[0]
        label = f"{name} ({first['n']:,}×{first['dim']} {first['dtype']})"
        time_rows.append(
            [label, first["order"], first["n_threads"]]
            + [mean_std([r["times"].get(s, np.nan) for r in rs], "{:.2f}") for s in STAGES]
            + [mean_std([r["total_time"] for r in rs], "{:.2f}")]
        )
        quality_rows.append(
            [
                label,
                mean_std([r["knn_recall"] for r in rs], "{:.4f}"),
                mean_std([r["n_layers"] for r in rs], "{:.1f}"),
                " / ".join(str(r["closest_clusters"]) for r in rs),
                first["n_classes"],
                mean_std([r["noise_fraction"] for r in rs]),
                mean_std([r["ari"] for r in rs]),
                mean_std([r["ami"] for r in rs]),
            ]
        )
        memory_rows.append(
            [label]
            + [
                mean_std([r["rss_before_fit_mb"] for r in rs], "{:.0f}")
                if first["rss_before_fit_mb"] is not None
                else "n/a"
            ]
            + [
                mean_std([r["stage_peak_rss_mb"].get(s, np.nan) for r in rs], "{:.0f}")
                if first["stage_peak_rss_mb"]
                else "n/a"
                for s in STAGES[:5]
            ]
            + [mean_std([r["process_peak_rss_mb"] for r in rs], "{:.0f}")]
        )
    return time_rows, quality_rows, memory_rows


def baseline_rows(runs, baseline_runs):
    """Mean of each metric per (dataset, order, n, n_threads), new vs baseline."""
    def key(r):
        return (r["dataset"], r["order"], r["n"], r["n_threads"])

    def means(rs):
        out = {s: np.mean([r["times"].get(s, np.nan) for r in rs]) for s in STAGES}
        out["total"] = np.mean([r["total_time"] for r in rs])
        out["peak RSS"] = np.mean([r["process_peak_rss_mb"] for r in rs])
        for m in ("knn_recall", "ari", "ami"):
            out[m] = np.mean([r[m] for r in rs])
        return out

    grouped = {}
    for r in runs:
        grouped.setdefault(key(r), [[], []])[0].append(r)
    for r in baseline_runs:
        if key(r) in grouped:
            grouped[key(r)][1].append(r)
    rows = []
    for k, (new, old) in grouped.items():
        if not old:
            rows.append([k[0], k[1], f"{k[2]:,}", k[3], "no matching baseline run"])
            continue
        mn, mo = means(new), means(old)
        cells = []
        for m in ["knn_graph", "node_embedding", "cluster_embedding", "total", "peak RSS"]:
            cells.append(f"{mo[m]:.2f} → {mn[m]:.2f} ({(mn[m] / mo[m] - 1) * 100:+.0f}%)")
        for m in ("knn_recall", "ari", "ami"):
            cells.append(f"{mo[m]:.3f} → {mn[m]:.3f} ({mn[m] - mo[m]:+.3f})")
        rows.append([k[0], k[1], f"{k[2]:,}", k[3]] + cells)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(parser, ["mnist", "fashion", "mnist-int8", "mnist-uint8"])
    parser.add_argument("--baseline", default=None, help="--json output to compare with")
    parser.add_argument(
        "--legacy-base",
        action="store_true",
        help="use EVoC's layout before its current defaults (momentum, clip, "
        "strength 1, 50 epochs, 'distance' persistence weighting)",
    )
    args = parser.parse_args()
    if args.n_threads:
        numba.set_num_threads(args.n_threads)
    params = evoc_defaults(legacy=args.legacy_base)
    print(
        f"numba threads: {numba.get_num_threads()}, seeds: {args.seeds}, "
        f"git: {git_revision()}",
        flush=True,
    )

    monitor = RSSMonitor()
    if not monitor.available:
        print("psutil not installed: per-stage peak RSS not available", flush=True)
    runs = []
    try:
        for spec in args.datasets:
            runs += bench_dataset(spec, args, params, monitor)
    finally:
        monitor.close()

    time_rows, quality_rows, memory_rows = summarise(runs)
    table(
        "Stage times (s)",
        ["data", "order", "threads"] + STAGES + ["total"],
        time_rows,
    )
    table(
        "Quality: k-NN recall@15 of knn_graph vs brute force (2,000 rows, tie-aware); "
        "ARI / AMI of the layer closest to the number of classes (noise as a class)",
        ["data", "k-NN recall", "layers", "clusters (per seed)", "classes", "noise", "ARI", "AMI"],
        quality_rows,
    )
    table(
        "RSS (MB): before the fit (data, warm-up and compiled code already loaded), "
        "peak per stage (sampled every 5 ms) and process high-water mark",
        ["data", "before fit"] + STAGES[:5] + ["process peak"],
        memory_rows,
    )
    if args.baseline:
        with open(os.path.expanduser(args.baseline)) as f:
            baseline = json.load(f)
        table(
            f"Change against {args.baseline} (git {baseline['meta'].get('git')}): "
            "baseline → now",
            ["data", "order", "n", "threads", "knn_graph (s)", "node_embedding (s)",
             "cluster_embedding (s)", "total (s)", "peak RSS (MB)",
             "k-NN recall", "ARI", "AMI"],
            baseline_rows(runs, baseline["runs"]),
        )
    if args.json:
        write_json(args.json, dict(meta=run_metadata(args), params=params, runs=runs))


if __name__ == "__main__":
    main()
