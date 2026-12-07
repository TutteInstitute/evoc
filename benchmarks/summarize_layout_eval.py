"""Condensed markdown tables from ``layout_quality_eval.py --json`` files.

One table per dataset with, per config, mean ± std over seeds of the ARI and
AMI of the layer closest to the class count, its clustered-only ARI (with
coverage) and AMI, the best layer's ARI, the number of layers, the cluster count of the
closest layer per seed, ARI between seeds, k-NN preservation, silhouette and
layout time. Results with initialization data (``layout_quality_eval.py``
with ``"init"`` configs) add the auto-selected (most persistent) layer, init
and whole-fit time, and with ``--init-quality`` the initialization's own
clustering quality.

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
has_init = any("init_time" in r for r in runs)
has_init_quality = any(r.get("init_quality") for r in runs)
for ds in sorted({k[0] for k in groups}):
    print(f"\n**{ds}**\n")
    header = ["config", "ARI", "AMI", "ARI clust. @ cov", "AMI clust.", "best-layer ARI",
              "layers", "clusters@closest", "seed ARI", "kNN", "silh.", "layout s"]
    if has_init:
        header += ["auto-layer ARI / AMI (clusters)", "init s", "fit s"]
    if has_init_quality:
        header += ["init-only ARI / AMI"]
    print("| " + " | ".join(header) + " |")
    print("|---" * len(header) + "|")
    for (d, c), rs in groups.items():
        if d != ds: continue
        cl = [r["closest"] for r in rs]
        row = [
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
        ]
        if has_init:
            auto = [r.get("auto") for r in rs if r.get("auto")]
            row.append(
                f'{np.mean([a["ari"] for a in auto]):.3f} / {np.mean([a["ami"] for a in auto]):.3f} '
                f'({"/".join(str(a["clusters"]) for a in auto)})' if auto else ""
            )
            init_t = [r.get("init_time", np.nan) for r in rs]
            row.append(f"{np.nanmean(init_t):.2f}")
            row.append(f'{np.nanmean([r.get("graph_time", np.nan) + r.get("init_time", np.nan) + r["layout_time"] + r["cluster_time"] for r in rs]):.2f}')
        if has_init_quality:
            iq = [r.get("init_quality") for r in rs if r.get("init_quality")]
            row.append(
                f'{np.mean([q["ari"] for q in iq]):.3f} / {np.mean([q["ami"] for q in iq]):.3f}' if iq else ""
            )
        print("| " + " | ".join(row) + " |")
