"""Microbenchmark of EVoC's exact int8 dot loops against ``dot_s8`` / ``dot4_s8``.

Compares, in ns per int8 dot product over 2M random (query, row) pairs:

* ``build1``: the NN-descent pairwise loop (``fast_int_inner_product_dissimilarity``,
  int32 accumulator, the loop of ``fast_int_cosine_dissimilarity``);
* ``search1``: the search kernel's ``int8_distance`` (int64 accumulator, as
  numba types it);
* ``loop4``: the one-vs-four loop of the build's local join and the search
  (``evoc.search.kernels._four_dots_int8``, int64 accumulators);
* ``loop4_i32``: the same loop with int32 accumulators (the cheapest
  alternative fix);
* ``<family> 1`` / ``4``: ``dot_s8`` / ``dot4_s8`` of every signed family
  this CPU compiles (``available_s8_modes()``).

"hot" draws the rows from 64 rows (cache resident), "cold" from ~200 MB. Run
single-threaded, and with a separate numba cache per target CPU:

    NUMBA_NUM_THREADS=1 python benchmarks/int8_dot_bench.py
    NUMBA_CPU_NAME=apple-m1 NUMBA_CACHE_DIR=/tmp/nb-m1 NUMBA_NUM_THREADS=1 \\
        python benchmarks/int8_dot_bench.py

``--json out.json`` saves the table.
"""
import argparse
import json
import time

import numba
import numpy as np

from evoc.int8_nndescent import fast_int_inner_product_dissimilarity
from evoc.integer_dot import available_s8_modes, s8_kernels_for
from evoc.search.kernels import _four_dots_int8, int8_distance


@numba.njit(boundscheck=False)
def run_build1(data, ps, qs):
    acc = np.float32(0)
    for i in range(ps.shape[0]):
        acc += fast_int_inner_product_dissimilarity(data[ps[i]], data[qs[i]])
    return acc


@numba.njit(boundscheck=False, fastmath=True)
def run_search1(data, ps, qs):
    acc = np.float32(0)
    one = np.float32(1.0 / 16384.0)
    for i in range(ps.shape[0]):
        acc += int8_distance(data[ps[i]], data[qs[i]], one, one)
    return acc


@numba.njit(boundscheck=False)
def run_loop4(data, ps, qs):
    acc = np.int64(0)
    for i in range(0, ps.shape[0] - 3, 4):
        a, b, c, d = _four_dots_int8(
            data[ps[i]], data[qs[i]], data[qs[i + 1]], data[qs[i + 2]], data[qs[i + 3]]
        )
        acc += a + b + c + d
    return acc


@numba.njit(
    fastmath=True,
    boundscheck=False,
    inline="always",
    locals={"s0": numba.int32, "s1": numba.int32, "s2": numba.int32, "s3": numba.int32},
)
def _four_dots_int8_i32(x, y0, y1, y2, y3):
    s0 = s1 = s2 = s3 = np.int32(0)
    for t in range(x.shape[0]):
        xv = np.int32(x[t])
        s0 += xv * np.int32(y0[t])
        s1 += xv * np.int32(y1[t])
        s2 += xv * np.int32(y2[t])
        s3 += xv * np.int32(y3[t])
    return s0, s1, s2, s3


@numba.njit(boundscheck=False)
def run_loop4_i32(data, ps, qs):
    acc = np.int64(0)
    for i in range(0, ps.shape[0] - 3, 4):
        a, b, c, d = _four_dots_int8_i32(
            data[ps[i]], data[qs[i]], data[qs[i + 1]], data[qs[i + 2]], data[qs[i + 3]]
        )
        acc += a + b + c + d
    return acc


def kernel_runners(mode):
    dot_s8, dot4_s8 = s8_kernels_for(mode)

    @numba.njit(boundscheck=False)
    def run1(data, ps, qs):
        acc = np.int64(0)
        for i in range(ps.shape[0]):
            acc += dot_s8(data, qs[i], data[ps[i]])
        return acc

    @numba.njit(boundscheck=False)
    def run4(data, ps, qs):
        acc = np.int64(0)
        for i in range(0, ps.shape[0] - 3, 4):
            a, b, c, d = dot4_s8(data, qs[i], qs[i + 1], qs[i + 2], qs[i + 3], data[ps[i]])
            acc += a + b + c + d
        return acc

    return run1, run4


def best(f, *args, reps=5):
    f(*args)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        f(*args)
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dims", type=int, nargs="+",
                        default=[384, 512, 768, 784, 1024, 1280, 1536, 3072])
    parser.add_argument("--pairs", type=int, default=2_000_000)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    m = args.pairs
    modes = available_s8_modes()
    runners = {mode: kernel_runners(mode) for mode in modes}
    baselines = [
        ("build1", run_build1), ("search1", run_search1),
        ("loop4", run_loop4), ("loop4_i32", run_loop4_i32),
    ]
    print(f"target {numba.config.CPU_NAME or 'host'}; ns per dot product")
    header = f"{'dim':>5} {'regime':6}" + "".join(f" {name:>9}" for name, _ in baselines)
    for mode in modes:
        header += f" | {mode + ' 1':>10} {'4':>6}"
    print(header)
    rows = []
    for dim in args.dims:
        for regime, n in (("hot", 64), ("cold", max(20000, int(2e8 // dim)))):
            data = rng.integers(-128, 128, (n, dim), dtype=np.int8)
            ps = rng.integers(0, n, m).astype(np.int32)
            qs = rng.integers(0, n, m).astype(np.int32)
            row = {"dim": dim, "regime": regime}
            for name, f in baselines:
                row[name] = best(f, data, ps, qs) / m * 1e9
            for mode in modes:
                run1, run4 = runners[mode]
                row[mode + "1"] = best(run1, data, ps, qs) / m * 1e9
                row[mode + "4"] = best(run4, data, ps, qs) / m * 1e9
            line = f"{dim:5d} {regime:6}" + "".join(f" {row[name]:9.2f}" for name, _ in baselines)
            for mode in modes:
                line += f" | {row[mode + '1']:10.2f} {row[mode + '4']:6.2f}"
            print(line, flush=True)
            rows.append(row)
            del data
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"target": numba.config.CPU_NAME or "host", "modes": modes, "rows": rows}, f)


if __name__ == "__main__":
    main()
