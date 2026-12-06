"""Microbenchmark of the SQ8 integer dot kernels against EVoC's float kernels.

Times ``dot_u8`` / ``dot4_u8`` (uint8 codes x int8 weights, see
``evoc/integer_dot.py``) against ``fast_cosine`` and a four-at-a-time float
dot, per distance, for 2M random pairs: "hot" draws the pairs from 64 rows
(cache resident), "cold" from ~200 MB of rows. Run single-threaded:

    NUMBA_NUM_THREADS=1 python benchmarks/integer_dot_bench.py
"""
import sys, time, numpy as np, numba
from evoc import integer_dot as mod
dot_u8, dot4_u8 = mod.dot_u8, mod.dot4_u8
from evoc.float_nndescent import fast_cosine, EXP_NEG_INF

@numba.njit(fastmath=True, boundscheck=False)
def four_float(x, y0, y1, y2, y3):
    s0 = s1 = s2 = s3 = np.float32(0.0)
    for d in range(x.shape[0]):
        xv = x[d]
        s0 += xv * y0[d]; s1 += xv * y1[d]; s2 += xv * y2[d]; s3 += xv * y3[d]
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
        x = data[ps[i]]
        a, b, c, d = four_float(x, data[qs[i]], data[qs[i+1]], data[qs[i+2]], data[qs[i+3]])
        acc += a + b + c + d
    return acc

@numba.njit(boundscheck=False)
def run_u8_1(codes, weights, ps, qs):
    acc = np.int64(0)
    for i in range(ps.shape[0]):
        acc += dot_u8(codes, qs[i], weights[ps[i]])
    return acc

@numba.njit(boundscheck=False)
def run_u8_4(codes, weights, ps, qs):
    acc = np.int64(0)
    for i in range(0, ps.shape[0] - 3, 4):
        a, b, c, d = dot4_u8(codes, qs[i], qs[i+1], qs[i+2], qs[i+3], weights[ps[i]])
        acc += a + b + c + d
    return acc

def best(f, *a, reps=5):
    f(*a); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(*a); ts.append(time.perf_counter() - t)
    return min(ts)

rng = np.random.default_rng(0)
m = 2_000_000
print("dim  regime  f1_ns  u8_1_ns  ratio1  f4_ns  u8_4_ns  ratio4")
for dim in (384, 512, 768, 1024, 1536, 3072):
    width = -(-dim // 64) * 64
    for regime, n in (("hot", 64), ("cold", max(20000, int(2e9 // (dim * 4 * 10))))):
        n = min(n, int(1.2e9 // (dim * 4)))
        data = rng.standard_normal((n, dim), dtype=np.float32)
        data /= np.linalg.norm(data, axis=1, keepdims=True)
        codes = mod.aligned_padded_codes(rng.integers(0, 256, (n, dim), dtype=np.uint8))
        weights = mod.aligned_padded_codes(rng.integers(0, 256, (n, dim), dtype=np.uint8)).view(np.int8).reshape(n, 1, width)
        ps = rng.integers(0, n, m).astype(np.int32); qs = rng.integers(0, n, m).astype(np.int32)
        t1 = best(run_float1, data, ps, qs) / m * 1e9
        u1 = best(run_u8_1, codes, weights, ps, qs) / m * 1e9
        t4 = best(run_float4, data, ps, qs) / m * 1e9
        u4 = best(run_u8_4, codes, weights, ps, qs) / m * 1e9
        print(f"{dim:5d} {regime:5s} {t1:7.1f} {u1:7.1f} {t1/u1:6.2f} {t4:7.1f} {u4:7.1f} {t4/u4:6.2f}  (n={n})", flush=True)
        del data, codes, weights
