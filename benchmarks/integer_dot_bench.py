"""Microbenchmark of the SQ8 integer dot kernel families against EVoC's float kernels.

Times ``dot_u8`` / ``dot4_u8`` (uint8 codes x int8 weights, see
``evoc/integer_dot.py``) of every kernel family this CPU compiles
(``available_modes()``: vnni, i8mm, dotprod, generic) against ``fast_cosine``
and a four-at-a-time float dot, per distance, for 2M random pairs: "hot"
draws the pairs from 64 rows (cache resident), "cold" from ~200 MB of rows.
Run single-threaded:

    NUMBA_NUM_THREADS=1 python benchmarks/integer_dot_bench.py
"""
import time

import numba
import numpy as np

from evoc.float_nndescent import fast_cosine
from evoc.integer_dot import aligned_padded_codes, available_modes, kernels_for


@numba.njit(fastmath=True, boundscheck=False)
def four_float(x, y0, y1, y2, y3):
    s0 = s1 = s2 = s3 = np.float32(0.0)
    for d in range(x.shape[0]):
        xv = x[d]
        s0 += xv * y0[d]
        s1 += xv * y1[d]
        s2 += xv * y2[d]
        s3 += xv * y3[d]
    return s0, s1, s2, s3


@numba.njit(boundscheck=False)
def run_float1(data, ps, qs):
    acc = np.float32(0)
    for i in range(ps.shape[0]):
        acc += fast_cosine(data[ps[i]], data[qs[i]])
    return acc


@numba.njit(boundscheck=False)
def run_float4(data, ps, qs):
    acc = np.float32(0)
    for i in range(0, ps.shape[0] - 3, 4):
        a, b, c, d = four_float(
            data[ps[i]], data[qs[i]], data[qs[i + 1]], data[qs[i + 2]], data[qs[i + 3]]
        )
        acc += a + b + c + d
    return acc


def integer_runners(mode):
    dot_u8, dot4_u8, _, _ = kernels_for(mode)

    @numba.njit(boundscheck=False)
    def run1(codes, weights, ps, qs):
        acc = np.int64(0)
        for i in range(ps.shape[0]):
            acc += dot_u8(codes, qs[i], weights[ps[i]])
        return acc

    @numba.njit(boundscheck=False)
    def run4(codes, weights, ps, qs):
        acc = np.int64(0)
        for i in range(0, ps.shape[0] - 3, 4):
            a, b, c, d = dot4_u8(codes, qs[i], qs[i + 1], qs[i + 2], qs[i + 3], weights[ps[i]])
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
    rng = np.random.default_rng(0)
    m = 2_000_000
    modes = available_modes()
    runners = {mode: integer_runners(mode) for mode in modes}
    print("ns per distance; ratio = float / integer (higher is better)")
    header = f"{'dim':>5} {'regime':6} {'f1':>7} {'f4':>7}"
    for mode in modes:
        header += f" | {mode + ' 1':>12} {'4':>6} {'r1':>5} {'r4':>5}"
    print(header)
    for dim in (384, 512, 768, 1024, 1536, 3072):
        width = -(-dim // 64) * 64
        for regime, n in (("hot", 64), ("cold", max(20000, int(2e9 // (dim * 4 * 10))))):
            n = min(n, int(1.2e9 // (dim * 4)))
            data = rng.standard_normal((n, dim), dtype=np.float32)
            data /= np.linalg.norm(data, axis=1, keepdims=True)
            codes = aligned_padded_codes(rng.integers(0, 256, (n, dim), dtype=np.uint8))
            weights = (
                aligned_padded_codes(rng.integers(0, 256, (n, dim), dtype=np.uint8))
                .view(np.int8)
                .reshape(n, 1, width)
            )
            ps = rng.integers(0, n, m).astype(np.int32)
            qs = rng.integers(0, n, m).astype(np.int32)
            f1 = best(run_float1, data, ps, qs) / m * 1e9
            f4 = best(run_float4, data, ps, qs) / m * 1e9
            line = f"{dim:5d} {regime:6} {f1:7.1f} {f4:7.1f}"
            for mode in modes:
                run1, run4 = runners[mode]
                u1 = best(run1, codes, weights, ps, qs) / m * 1e9
                u4 = best(run4, codes, weights, ps, qs) / m * 1e9
                line += f" | {u1:12.1f} {u4:6.1f} {f1 / u1:5.2f} {f4 / u4:5.2f}"
            print(line, flush=True)
            del data, codes, weights


if __name__ == "__main__":
    main()
