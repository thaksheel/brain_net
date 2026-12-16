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

OUT = "./exports/W51"
monitor_metric = "accuracy"
datasets = [
    dict(
        root="./data/snap/reddit_threads/", name="Reddit", max_graphs=20_000
    ),  # num_graphs=208k
    dict(root="./data/snap/github_stargazers/", name="GitHub"),  # num_graphs=12k
    dict(
        root="./data/snap/twitch_egos/", name="Twitch", max_graphs=20_000
    ),  # num_graphs=127k
    dict(root="./data/snap/deezer_ego_nets/", name="Deezer"),  # num_graphs=9.6k
]
methods = [
    "T-MPHN",
    "H-MPHN",
    "T-Spectral",
    "T-Spatial",
    "H-Spectral",
    "H-Spatial",
]
dense = ("T-Spectral", "T-Spatial", "H-Spectral", "H-Spatial")
dense_batch_size = 4
seeds = list(range(42, 42 + 5))
max_nodes = 100
TUNE = True
gs_max_iter = 15

baselines = list(EMBEDDING_METHODS)
contrasts = [c for c in final_contrasts() if c[1] in methods and c[2] in methods]
contrasts += [(f"H-MPHN vs {b}", b, "H-MPHN") for b in baselines]
contrasts += [(f"GATConv vs {b}", b, "GATConv") for b in baselines]
metrics = ("accuracy", "roc_auc", "balanced_accuracy", "f1")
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

affichage = Affichage(outdir=OUT, show=False)
all_runs, all_searches = [], []
for spec in datasets:
    dataset = SNAPDataset(**spec, features="ppr", max_nodes=max_nodes)
    print(dataset.summary().to_string())
    params = Params(
        method="H-MPHN",
        dataset=spec["name"],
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
        device="cuda",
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
        params_dir="./exports/params",
        class_weight="balanced",
        patience=None,
    )
    for method in methods:
        if TUNE:
            if method.startswith("H-"):
                search = hybrid_grid
            elif method in ("GATConv", "R4"):
                search = gnn_grid
            else:
                search = grid
            if method in dense:
                search = {**search, "batch_size": [dense_batch_size]}
            evaluation.tune_and_evaluate(
                dataset,
                method,
                search,
                seeds=seeds,
                maxiter=gs_max_iter,
                search_epochs=50,
                search_seeds=[42],
            )
        elif evaluation.has_saved(method):
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
        else:
            p = evaluation.for_method(method)
            if method in dense:
                p.batch_size = dense_batch_size
            evaluation.run_stratified_n_iterations(
                dataset, method, seeds=seeds, params=p
            )
    baseline = EmbeddingBaseline(
        params, monitor=monitor_metric, C=[1], class_weight="balanced"
    )
    baseline.evaluate(dataset, baselines, seeds=seeds)
    runs = evaluation.runs + baseline.runs
    affichage.report(
        runs,
        name=f"snap_{spec['name'].lower()}",
        searches=evaluation.searches,
        metric=monitor_metric,
    )
    all_runs += runs
    all_searches += evaluation.searches

snap_contrasts = affichage.contrast_table(
    all_runs, contrasts, metrics=("accuracy", "roc_auc")
)
print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
print(snap_contrasts[snap_contrasts.metric == "accuracy"].round(4).to_string())
affichage.export_excel(
    "snap_all.xlsx",
    runs=all_runs,
    searches=all_searches,
    sheets={
        "accuracy_table": affichage.paper_table(all_runs, "accuracy"),
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "f1_table": affichage.paper_table(all_runs, "f1"),
        "contrasts": snap_contrasts,
        "diagnostics": diagnostics_df(all_runs),
        "significance": affichage.significance_table(
            all_runs, "roc_auc", reference="GATConv"
        ),
    },
)
print("END SNAP")
