import os

os.environ.setdefault("MPLBACKEND", "Agg")

import math
import pickle
from pathlib import Path

from src import (
    EMBEDDING_METHODS,
    Affichage,
    EmbeddingBaseline,
    Evaluation,
    Params,
    SNAPDataset,
    TMPHNConfig,
)
from src.hybrid import diagnostics_df, final_contrasts
from src.parallel import run_parallel

OUT = Path("./exports/W51")
PARAMS_DIR = "./exports/params"

datasets = [
    dict(root="./data/snap/twitch_egos/", name="Twitch"),
    dict(root="./data/snap/github_stargazers/", name="GitHub"),
    dict(root="./data/snap/reddit_threads/", name="Reddit", max_graphs=20_000),
    dict(root="./data/snap/deezer_ego_nets/", name="Deezer"),
]
methods = [
    "T-MPHN",
    "H-MPHN",
    "T-Spectral",
    "T-Spatial",
    "H-Spectral",
    "H-Spatial",
]
monitor_metric = "accuracy"  # or "roc_auc"
dense = ("T-Spectral", "T-Spatial", "H-Spectral", "H-Spatial")
dense_batch_size = 4
seeds = list(range(42, 42 + 10))
max_nodes = 100
TUNE = False
maxiter, search_epochs, search_seeds = 30, 50, [42]

baselines = list(EMBEDDING_METHODS)
metrics = ("roc_auc", "accuracy", "balanced_accuracy", "f1")
grid = dict(
    lr=[1e-4, 5e-4, 1e-3, 5e-3],
    wd=[5e-4, 1e-3, 5e-3],
    num_layers=[2],
    batch_size=[32, 64],
    dropout=[0.5, 0.65],
    hid_dim=[64, 128],
)
gnn_grid = {**grid, "tmphn_config.mlp_dim": [32, 64, 128]}
hybrid_grid = {
    **gnn_grid,
    "tmphn_config.connectome_dim": [32, 64, 128],
    "tmphn_config.fusion": ["concat", "gate"],
    "tmphn_config.branch_dropout": [0.0, 0.2, 0.4],
    "tmphn_config.aux_weight": [0.0, 0.2, 0.5],
    "tmphn_config.node_features": ["fc", "identity"],
}


def search_grid(method):
    if method.startswith("H-"):
        search = hybrid_grid
    elif method in ("GATConv", "R4"):
        search = gnn_grid
    else:
        search = grid
    if method in dense:
        search = {**search, "batch_size": [dense_batch_size]}
    return search


def run_dataset(spec, device, progress):
    name = spec["name"]
    dataset = SNAPDataset(**spec, features="ppr", max_nodes=max_nodes)
    print(dataset.summary().to_string())
    params = Params(
        method="H-MPHN",
        dataset=name,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        M=3,
        Mlst=[3, 3],
        num_layers=2,
        hid_dim=64,
        epochs=100,
        lr=1e-3,
        wd=5e-4,
        dropout=0.5,
        train_ratio=0.7,
        valid_ratio=0.1,
        seed=42,
        device=device,
        batch_size=64,
        tmphn_config=TMPHNConfig(
            pool="mean",
            norm="rms",
            project_input=True,
            hyperedges="neighborhood",
            strategy="topk",
            checkpoint=True,
            chunk_size=2_000_000,
            keep_on_device=False,
            mlp_dim=64,
            connectome_dim=128,
            fusion="gate",
            branch_dropout=0.2,
            aux_weight=0.2,
            node_features="fc",
        ),
    )
    evaluation = Evaluation(
        params,
        task="graph",
        monitor=monitor_metric,
        params_dir=PARAMS_DIR,
        class_weight="balanced",
        patience=None,
        progress_bar=False,
    )
    progress.track(evaluation)
    for method in methods:
        combos = math.prod(len(v) for v in search_grid(method).values())
        progress.add(min(maxiter, combos) * len(search_seeds) * TUNE + len(seeds))
    progress.add(len(baselines) * len(seeds))

    for method in methods:
        if TUNE:
            progress.set(f"search {method}")
            evaluation.grid_search(
                dataset,
                method,
                search_grid(method),
                maxiter=maxiter,
                epochs=search_epochs,
                seeds=search_seeds,
                save=True,
            )
        progress.set(f"seeds {method}")
        if evaluation.has_saved(method):
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
        else:
            p = evaluation.for_method(method)
            if method in dense:
                p.batch_size = dense_batch_size
            evaluation.run_stratified_n_iterations(
                dataset, method, seeds=seeds, params=p
            )

    progress.set("baselines")
    baseline = EmbeddingBaseline(
        params, monitor=monitor_metric, C=[1], class_weight="balanced"
    )
    progress.wrap(baseline, "run")
    baseline.evaluate(dataset, baselines, seeds=seeds)

    progress.set("report")
    runs = evaluation.runs + baseline.runs
    Affichage(outdir=str(OUT), show=False).report(
        runs, name=f"snap_{name.lower()}", searches=evaluation.searches
    )
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs" / f"{name}.pkl", "wb") as f:
        pickle.dump({"runs": runs, "searches": evaluation.searches}, f)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    states = run_parallel(run_dataset, datasets, logdir=str(OUT / "logs"))
    print(states)

    all_runs, all_searches = [], []
    for spec in datasets:
        path = OUT / "runs" / f"{spec['name']}.pkl"
        if states.get(spec["name"]) == "done" and path.exists():
            with open(path, "rb") as f:
                saved = pickle.load(f)
            all_runs += saved["runs"]
            all_searches += saved["searches"]

    present = {r.method for r in all_runs}
    reference = "GATConv" if "GATConv" in present else "H-MPHN"
    contrasts = list(final_contrasts())
    contrasts += [(f"H-MPHN vs {b}", b, "H-MPHN") for b in baselines]
    contrasts += [(f"GATConv vs {b}", b, "GATConv") for b in baselines]
    contrasts = [c for c in contrasts if c[1] in present and c[2] in present]

    affichage = Affichage(outdir=str(OUT), show=False)
    snap_contrasts = affichage.contrast_table(
        all_runs, contrasts, metrics=("roc_auc", "accuracy")
    )
    print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
    print(snap_contrasts[snap_contrasts.metric == "roc_auc"].round(4).to_string())
    affichage.export_excel(
        "snap_all.xlsx",
        runs=all_runs,
        searches=all_searches,
        sheets={
            "auc_table": affichage.paper_table(all_runs, "roc_auc"),
            "accuracy_table": affichage.paper_table(all_runs, "accuracy"),
            "f1_table": affichage.paper_table(all_runs, "f1"),
            "contrasts": snap_contrasts,
            "diagnostics": diagnostics_df(all_runs),
            "significance": affichage.significance_table(
                all_runs, "roc_auc", reference=reference
            ),
        },
    )
    print("END SNAP")
