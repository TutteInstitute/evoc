# EVoC benchmarks

| script | what it measures |
|---|---|
| `predict_update_bench.py` | `SearchIndex` search, `predict`, `update` and moving-window refits |
| `fit_stage_bench.py` | time and peak RSS of each stage of an EVoC fit (`knn_graph`, `neighbor_graph_matrix`, `label_propagation_init`, `node_embedding`, `cluster_embedding`), k-NN recall against brute force, and ARI / AMI with the true labels |
| `layout_quality_eval.py` | a grid of `node_embedding` options (optimizer, gradient cap, repulsion strength, hard negatives, …) scored on clustering quality, seed stability, k-NN preservation and silhouette |
| `layout_timing.py` | median `node_embedding` time per layout config and thread count (e.g. with and without the lookup table) |
| `summarize_layout_eval.py` | condensed per-dataset tables from `layout_quality_eval.py --json` output |

All three print markdown tables. Run them from the repository root with EVoC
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

# The staged grids behind results/layout_eval.md (a: cap x strength, b: Adam,
# c: hard negatives, d: retune, epochs: 100 epochs)
python benchmarks/layout_quality_eval.py --datasets mnist fashion --seeds 3 --stage a b --json ab.json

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

### Fine-grained sets (many classes)

`make_finegrained_sets.py` builds the sets used for the fine-grained part of
`results/layout_eval.md` (run it in the same separate environment, plus
`anndata` and `scanpy`):

| set | n | classes | source (download size) |
|---|---|---|---|
| Tabula Muris Senis FACS | 110,824 cells | 120 cell types (207 tissue x type) | figshare 8273102, `tabula-muris-senis-facs-official-raw-obj.h5ad` (2.3 GB) |
| Tabula Muris Senis droplet | 245,389 cells | 123 cell types (169 tissue x type) | same article, `tabula-muris-senis-droplet-official-raw-obj.h5ad` (3.9 GB) |
| DBpedia classes, level 3 | 337,739 abstracts | 219 (70 at level 2) | HF `DeveloperOats/DBPedia_Classes` CSVs (213 MB), embedded with all-MiniLM-L6-v2 |
| CIFAR-100 | 60,000 images | 100 | the HF dataset `lmcinnes/evoc_bench_cifar100` (1280-d embeddings) |

Single-cell counts are normalised, log-transformed, restricted to 4,000
highly variable genes, scaled and reduced to 512 principal components.

```bash
R=~/.cache/evoc_bench/raw
mkdir -p $R/tms_facs $R/tms_droplet $R/dbpedia
curl -L -o $R/tms_facs/tabula-muris-senis-facs-official-raw-obj.h5ad https://ndownloader.figshare.com/files/23939711
curl -L -o $R/tms_droplet/tabula-muris-senis-droplet-official-raw-obj.h5ad https://ndownloader.figshare.com/files/23938934
for f in train val test; do curl -L -o $R/dbpedia/DBPEDIA_$f.csv https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes/resolve/main/DBPEDIA_$f.csv; done
python benchmarks/make_finegrained_sets.py tms-facs tms-droplet dbpedia cifar100
E=~/.cache/evoc_bench/embeddings
python benchmarks/layout_quality_eval.py --stage fine fine-epochs --seeds 3 \
    --datasets npy:$E/tms_facs_pca512_X.npy:$E/tms_facs_pca512_y.npy
```

To exercise EVoC's quantized paths on the same embeddings, save an int8 copy
(`np.round(X / np.abs(X).max() * 127).astype(np.int8)`) or a binary copy
(`np.packbits(X > 0, axis=1)`, which EVoC reads as uint8 bit vectors) next to
the float one and point `npy:` at it.
