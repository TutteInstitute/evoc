"""Build fine-grained labelled sets for the EVoC benchmarks as ``.npy`` pairs.

Run it in a separate environment with ``anndata``, ``scanpy``, ``pandas``,
``pyarrow``, ``torch`` and ``sentence-transformers``; it writes
``<out>/<name>_X.npy`` (float32) and ``<out>/<name>_y.npy`` for
``npy:<X>:<y>`` dataset specs. Inputs are read from ``--raw`` (download them
first; see benchmarks/README.md):

* ``tms-facs`` / ``tms-droplet``: Tabula Muris Senis raw-count h5ad files
  (figshare article 8273102, ``tabula-muris-senis-{facs,droplet}-official-raw-obj.h5ad``).
  Cells without a cell-ontology class are dropped; counts are normalised to
  1e4 per cell, log1p-transformed, restricted to 4,000 highly variable genes,
  scaled (clipped at 10) and projected on 512 principal components. Labels:
  ``cell_ontology_class`` (``_y``) and tissue x cell type (``_tissue_y``).
* ``dbpedia``: DBpedia classes (HF ``DeveloperOats/DBPedia_Classes`` CSVs),
  train + val + test, embedded with sentence-transformers models (by default
  all-MiniLM-L6-v2). Labels: level 3 (219 classes, ``_y``) and level 2
  (``_l2_y``).
* ``cifar100``: the cached HF dataset ``lmcinnes/evoc_bench_cifar100``
  (``embedding``, ``target`` columns).

Usage::

    python benchmarks/make_finegrained_sets.py tms-facs tms-droplet dbpedia cifar100 \\
        [--raw ~/.cache/evoc_bench/raw] [--out ~/.cache/evoc_bench/embeddings] \\
        [--models sentence-transformers/all-MiniLM-L6-v2]
"""
import argparse
import glob
import os
import time

import numpy as np


def encode_labels(values):
    _, codes = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return codes.astype(np.int32)


def save(out, name, X, labels):
    np.save(os.path.join(out, f"{name}_X.npy"), np.ascontiguousarray(X, dtype=np.float32))
    for suffix, y in labels.items():
        y = encode_labels(y)
        np.save(os.path.join(out, f"{name}{suffix}_y.npy"), y)
        print(f"  {name}{suffix}: {X.shape}, {len(np.unique(y))} classes", flush=True)


def tabula_muris_senis(raw, out, method, n_pcs=512, n_genes=4000):
    import anndata
    import scanpy as sc

    path = os.path.join(
        raw, f"tms_{method}", f"tabula-muris-senis-{method}-official-raw-obj.h5ad"
    )
    start = time.perf_counter()
    adata = anndata.read_h5ad(path)
    print(f"{method}: {adata.shape}, columns {list(adata.obs.columns)}", flush=True)
    cell_type = adata.obs["cell_ontology_class"].astype(str)
    keep = ~cell_type.isin(["nan", "", "None"]).to_numpy()
    adata = adata[keep].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_genes)
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=n_pcs, svd_solver="arpack", random_state=0)
    obs = adata.obs
    save(
        out,
        f"tms_{method}_pca{n_pcs}",
        adata.obsm["X_pca"],
        {
            "": obs["cell_ontology_class"].astype(str),
            "_tissue": obs["tissue"].astype(str) + "/" + obs["cell_ontology_class"].astype(str),
        },
    )
    print(f"  {time.perf_counter() - start:.0f}s", flush=True)


def dbpedia(raw, out, models, batch_size=256):
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    frames = [
        pd.read_csv(os.path.join(raw, "dbpedia", f"DBPEDIA_{split}.csv"))
        for split in ("train", "val", "test")
    ]
    df = pd.concat(frames, ignore_index=True)
    print(f"dbpedia: {len(df)} rows, {df['l3'].nunique()} l3 classes", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for model_name in models:
        start = time.perf_counter()
        model = SentenceTransformer(model_name, device=device)
        X = model.encode(
            df["text"].tolist(),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        short = model_name.split("/")[-1].replace("all-", "").replace("-", "").lower()
        save(out, f"dbpedia_{short}", X, {"": df["l3"], "_l2": df["l2"]})
        print(f"  {model_name}: {time.perf_counter() - start:.0f}s", flush=True)


def cifar100(out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/datasets--lmcinnes--evoc_bench_cifar100/"
                "snapshots/*/data/*.parquet"
            )
        )
    )
    table = pa.concat_tables([pq.read_table(f) for f in files])
    X = np.asarray(table.column("embedding").to_pylist(), dtype=np.float32)
    save(out, "cifar100_evoc_bench", X, {"": table.column("target").to_numpy()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "sets", nargs="+", choices=["tms-facs", "tms-droplet", "dbpedia", "cifar100"]
    )
    parser.add_argument("--raw", default="~/.cache/evoc_bench/raw")
    parser.add_argument("--out", default="~/.cache/evoc_bench/embeddings")
    parser.add_argument(
        "--models", nargs="+", default=["sentence-transformers/all-MiniLM-L6-v2"]
    )
    args = parser.parse_args()
    raw, out = os.path.expanduser(args.raw), os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    for name in args.sets:
        if name.startswith("tms-"):
            tabula_muris_senis(raw, out, name[4:])
        elif name == "dbpedia":
            dbpedia(raw, out, args.models)
        else:
            cifar100(out)


if __name__ == "__main__":
    main()
