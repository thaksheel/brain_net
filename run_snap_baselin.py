from src import (
    Affichage,
    EmbeddingBaseline,
    Evaluation,
    Params,
    SNAPDataset,
    TMPHNConfig,
)
from src.hybrid import diagnostics_df, final_contrasts

datasets = [
    dict(root="./data/snap/deezer_ego_nets/", name="Deezer"),
    # dict(root="./data/snap/github_stargazers/", name="GitHub"),
    # dict(root="./data/snap/reddit_threads/", name="Reddit", max_graphs=20_000),
]
methods = [
    "GATConv",
    "T-MPHN",
    "T-Spectral",
    "T-Spatial",
    "H-MPHN",
    "H-Spectral",
    "H-Spatial",
]
dense = ("T-Spectral", "T-Spatial", "H-Spectral", "H-Spatial")
dense_batch_size = 4
seeds = list(range(42, 42 + 4))
max_nodes = 100
TUNE = False

baselines_methods = {
    "NetLSD": ("netlsd", "NetLSD"),
    "FGSD": ("fgsd", "FGSD"),
    "GeoScattering": ("geoscattering", "GeoScattering"),
    "FEATHER": ("feathergraph", "FeatherGraph"),
}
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

affichage = Affichage(outdir="./exports/snap", show=False)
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

    # NOTE: doing THGNN evaluations 
    evaluation = Evaluation(
        params,
        task="graph",
        monitor="roc_auc",
        params_dir="./params/snap",
        class_weight="balanced",
        patience=None,
    )
    for method in methods:
        p = evaluation.for_method(method)
        if method in dense:
            p.batch_size = dense_batch_size
        evaluation.run_stratified_n_iterations(
            dataset, method, seeds=seeds, params=p
        )

    # NOTE: doing baseline methods evaluations 
    baseline = EmbeddingBaseline(
        params, monitor="roc_auc", C=(0.01, 0.1, 1.0, 10.0), class_weight="balanced"
    )
    baseline.evaluate(dataset, baselines_methods, seeds=seeds)
    runs = evaluation.runs + baseline.runs
    affichage.report(
        runs, name=f"snap_{spec['name'].lower()}", searches=evaluation.searches
    )
    all_runs += runs
    all_searches += evaluation.searches

print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
affichage.export_excel(
    "snap_all.xlsx",
    runs=all_runs,
    searches=all_searches,
    sheets={
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "accuracy_table": affichage.paper_table(all_runs, "accuracy"),
        "f1_table": affichage.paper_table(all_runs, "f1"),
        "diagnostics": diagnostics_df(all_runs),
        "significance": affichage.significance_table(
            all_runs, "roc_auc", reference="GATConv"
        ),
    },
)
print("END SNAP")
