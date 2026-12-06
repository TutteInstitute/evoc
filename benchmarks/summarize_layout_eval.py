"""Condensed markdown tables from ``layout_quality_eval.py --json`` files.

One table per dataset with, per config, mean ± std over seeds of the ARI and
AMI of the layer closest to the class count, its clustered-only ARI (with
coverage) and AMI, the best layer's ARI, the number of layers, the cluster count of the
closest layer per seed, ARI between seeds, k-NN preservation, silhouette and
layout time.

Usage::

    python benchmarks/summarize_layout_eval.py results1.json [results2.json ...]
"""
import json, sys
import numpy as np

def ms(v, f="{:.3f}"):
    v = np.asarray(v, dtype=float)
    return (f + " ± " + f).format(np.nanmean(v), np.nanstd(v))

# Files may repeat a config (e.g. 'default' in every stage); keep the first
runs, agree, seen = [], {}, set()
for path in sys.argv[1:]:
    d = json.load(open(path))
    for r in d["runs"]:
        key = (r["dataset"], r["config"], r["seed"])
        if key not in seen:
            seen.add(key)
            runs.append(r)
    for a in d["seed_agreement"]:
        agree.setdefault((a["dataset"], a["config"]), a["ari"])
groups = {}
for r in runs:
    groups.setdefault((r["dataset"], r["config"]), []).append(r)
for ds in sorted({k[0] for k in groups}):
    print(f"\n**{ds}**\n")
    print("| config | ARI | AMI | ARI clust. @ cov | AMI clust. | best-layer ARI | layers | clusters@closest | seed ARI | kNN | silh. | layout s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (d, c), rs in groups.items():
        if d != ds: continue
        cl = [r["closest"] for r in rs]
        print("| " + " | ".join([
            c, ms([x["ari"] for x in cl]), ms([x["ami"] for x in cl]),
            f'{np.mean([x["ari_clustered"] for x in cl]):.3f} @ {np.mean([x["coverage"] for x in cl]):.2f}',
            f'{np.nanmean([x.get("ami_clustered", np.nan) for x in cl]):.3f}',
            ms([r["best"]["ari"] for r in rs]),
            f'{np.mean([r["n_layers"] for r in rs]):.1f}',
            "/".join(str(x["clusters"]) for x in cl),
            ms(agree.get((d, c), [np.nan])),
            f'{np.mean([r["knn_preserved"] for r in rs]):.3f}',
            f'{np.nanmean([r["silhouette"] for r in rs]):.3f}',
            f'{np.mean([r["layout_time"] for r in rs]):.2f}',
        ]) + " |")
