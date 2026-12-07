# EVoC benchmarks

| script | what it measures |
|---|---|
| `predict_update_bench.py` | `SearchIndex` search, `predict`, `update` and moving-window refits |
| `fit_stage_bench.py` | time and peak RSS of each stage of an EVoC fit (`knn_graph`, `neighbor_graph_matrix`, `label_propagation_init`, `node_embedding`, `cluster_embedding`), k-NN recall against brute force, and ARI / AMI with the true labels |
| `layout_quality_eval.py` | a grid of `node_embedding` options (optimizer, gradient cap, repulsion strength, hard negatives, …) scored on clustering quality, seed stability, k-NN preservation and silhouette |
| `quantized_search_bench.py` | `SearchIndex` exact search (several `epsilon`) and SQ8 / SQ4 quantized search (several `candidate_width`): recall@10 against brute force, parallel batch, serial and single-query times, build time and memory; with `--predict`, `predict_layers` agreement with the exact search |
| `int8_dot_bench.py` | single-threaded ns per int8 dot product: EVoC's int8 build and search loops against the `dot_s8` / `dot4_s8` kernel families, cache-hot and cold |
| `rcm_order_experiment.py` | reverse Cuthill-McKee vertex order of the search index against its search-tree leaf order |

All of them print markdown tables. Run them from the repository root with EVoC
installed (`pip install -e .`). `psutil` is optional; `fit_stage_bench.py` uses
it for per-stage peak RSS. RSS numbers are absolute and carry over between
datasets in one run, so for memory comparisons run one dataset per invocation.

```bash
# Stage timings on MNIST and its quantized variants, 3 seeds, saved as a baseline
python benchmarks/fit_stage_bench.py --datasets mnist mnist-int8 mnist-uint8 --seeds 3 --json baseline.json

# The same after a change, with the deltas against the baseline
python benchmarks/fit_stage_bench.py --datasets mnist mnist-int8 mnist-uint8 --seeds 3 --baseline baseline.json

# Layout grid (built-in configs; ones that need options node_embedding lacks are skipped)
python benchmarks/layout_quality_eval.py --datasets mnist fashion --seeds 3 --json layout.json

# A custom grid
python benchmarks/layout_quality_eval.py --configs '[{"name": "default"}, {"name": "nsr2", "negative_sample_rate": 2.0}]'
```

Common options: `--datasets`, `--seeds N` (seeds 0..N-1), `--order shuffled|sorted`
(sorted puts rows in class-label order, which stresses order-dependent code),
`--n-threads`, `--max-rows` (subsample), `--json`, and `--no-warmup` (by default
every stage first runs on a 3,000-row subsample so JIT compilation isn't timed).
MNIST and Fashion-MNIST download to `~/.cache/evoc_bench` on first use
(`--data-dir` to change).

## Cached labelled embedding sets

Pixel datasets don't behave like the embedding vectors EVoC is built for, so
both scripts also accept `npy:<path_X>:<path_y>`: a float (or int8 / uint8)
array `X` of shape `(n, d)` and a label array `y` of length `n` (any dtype;
labels are re-encoded to `0..k-1`). The table name is the basename of `X`.

The recipes below make the suggested sets. They need `torch`,
`sentence-transformers`, `datasets`, `transformers` and `torchvision`, and
download models and data (from a few hundred MB to a few GB), so install them
in a separate environment and keep the outputs somewhere durable, e.g.
`~/.cache/evoc_bench/embeddings/`. A GPU (or Apple `mps`) helps a lot.

| set | n | classes | models (dimension) |
|---|---|---|---|
| 20 Newsgroups | 18,846 (fewer after dropping empty posts) | 20 | `all-MiniLM-L6-v2` (384), `all-mpnet-base-v2` (768) or `BAAI/bge-large-en-v1.5` (1024) |
| AG News | 127,600 | 4 | the same models |
| CIFAR-100 | 60,000 | 100 fine labels | CLIP `openai/clip-vit-base-patch32` (512) or `openai/clip-vit-large-patch14` (768) |

```python
# make_text_embeddings.py: 20 Newsgroups and AG News with sentence-transformers
import os
import numpy as np
from sentence_transformers import SentenceTransformer

OUT = os.path.expanduser("~/.cache/evoc_bench/embeddings")
os.makedirs(OUT, exist_ok=True)


def newsgroups():
    from sklearn.datasets import fetch_20newsgroups

    bunch = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    keep = [i for i, text in enumerate(bunch.data) if text.strip()]
    return [bunch.data[i] for i in keep], bunch.target[keep]


def ag_news():
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news")
    texts = ds["train"]["text"] + ds["test"]["text"]
    labels = np.array(ds["train"]["label"] + ds["test"]["label"])
    return texts, labels


for set_name, loader in [("20ng", newsgroups), ("agnews", ag_news)]:
    texts, labels = loader()
    np.save(f"{OUT}/{set_name}_y.npy", labels)
    for short, model_name in [
        ("minilm384", "sentence-transformers/all-MiniLM-L6-v2"),
        ("mpnet768", "sentence-transformers/all-mpnet-base-v2"),
    ]:
        model = SentenceTransformer(model_name)
        X = model.encode(
            texts, batch_size=128, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True,
        )
        np.save(f"{OUT}/{set_name}_{short}_X.npy", X.astype(np.float32))
```

```python
# make_cifar100_clip.py: CIFAR-100 (train + test) image embeddings with CLIP
import os
import numpy as np
import torch
from torchvision.datasets import CIFAR100
from transformers import CLIPModel, CLIPProcessor

OUT = os.path.expanduser("~/.cache/evoc_bench/embeddings")
ROOT = os.path.expanduser("~/.cache/evoc_bench/cifar100")
MODEL = "openai/clip-vit-base-patch32"  # or openai/clip-vit-large-patch14 (768-d)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = CLIPModel.from_pretrained(MODEL).to(device).eval()
processor = CLIPProcessor.from_pretrained(MODEL)
features, labels = [], []
for train in (True, False):
    data = CIFAR100(ROOT, train=train, download=True)
    for start in range(0, len(data), 256):
        batch = [data[i] for i in range(start, min(start + 256, len(data)))]
        inputs = processor(images=[img for img, _ in batch], return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        features.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        labels.extend(label for _, label in batch)
os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/cifar100_clip_X.npy", np.vstack(features).astype(np.float32))
np.save(f"{OUT}/cifar100_y.npy", np.array(labels))
```

Then, for example:

```bash
E=~/.cache/evoc_bench/embeddings
python benchmarks/fit_stage_bench.py --seeds 3 --datasets \
    npy:$E/20ng_minilm384_X.npy:$E/20ng_y.npy \
    npy:$E/20ng_mpnet768_X.npy:$E/20ng_y.npy \
    npy:$E/agnews_mpnet768_X.npy:$E/agnews_y.npy \
    npy:$E/cifar100_clip_X.npy:$E/cifar100_y.npy
```

To exercise EVoC's quantized paths on the same embeddings, save an int8 copy
(`np.round(X / np.abs(X).max() * 127).astype(np.int8)`) or a binary copy
(`np.packbits(X > 0, axis=1)`, which EVoC reads as uint8 bit vectors) next to
the float one and point `npy:` at it. Scaling each row to the int8 range
instead (`np.round(X / np.abs(X).max(axis=1, keepdims=True) * 127)`, saved as
`<set>_int8_X.npy`) keeps more precision for rows of small norm; the int8
kernel benchmarks used that.

## Search benchmarks

```bash
E=~/.cache/evoc_bench/embeddings
# Exact vs quantized search, and predict agreement with the exact search
python benchmarks/quantized_search_bench.py --datasets mnist mnist-int8 \
    npy:$E/cifar100_evoc_bench_X.npy:$E/cifar100_evoc_bench_y.npy --predict

# The exact search of another checkout, for before / after comparisons
PYTHONPATH=/path/to/other/checkout python benchmarks/quantized_search_bench.py \
    --datasets mnist --modes exact --json before.json

# Update costs with quantized search
python benchmarks/predict_update_bench.py --datasets mnist --skip search predict window \
    --prediction-data '{"search_quantization": "sq8"}'
```

`quantized_search_bench.py` takes `npy:<path_X>[:<path_y>]` sets too (a random
10,000-row hold-out is the queries) and caches k-NN graphs in
`~/.cache/evoc_bench/graphs` (`--graph-cache`). Configurations are timed in
interleaved rounds and medians reported; for before / after comparisons also
alternate the two checkouts' runs.

## Integer dot kernels

```bash
# int8 dot loops vs dot_s8 / dot4_s8, natively and on an M1 (DotProd only) target
NUMBA_NUM_THREADS=1 python benchmarks/int8_dot_bench.py --json native.json
NUMBA_CPU_NAME=apple-m1 NUMBA_CACHE_DIR=/tmp/nb-m1 NUMBA_NUM_THREADS=1 \
    python benchmarks/int8_dot_bench.py --json m1.json

# The SQ8 (u8 x s8) kernels against the float kernels
NUMBA_NUM_THREADS=1 python benchmarks/integer_dot_bench.py
```

`EVOC_INTEGER_DOT=<family>` forces a kernel family (see
`evoc.integer_dot.available_modes()` / `available_s8_modes()`); give each
family its own `NUMBA_CACHE_DIR`, as the disk cache does not see the choice.
