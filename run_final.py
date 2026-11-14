from src import (
    Affichage,
    Evaluation,
    NeuroGraphDataset,
    Params,
    TMPHNConfig,
    Preprocess,
    GraphDataset,
)
from src.hybrid import diagnostics_df, final_contrasts

contrasts = final_contrasts()
metrics = ("roc_auc", "balanced_accuracy", "f1", "sensitivity", "specificity")


# NOTE: --------------------> ADHD
atlas = ["Schaefer100", "AAL116", "PP264"]
rois = [100, 116, 264]
folder_name = "./data/adhd/"
methods = [
    "H-MPHN",
    "H-Spectral",
    "H-Spatial",
    "T-MPHN",
    "T-Spectral",
    "T-Spatial",
    "GATConv",
    "R4",
]
seeds = list(range(42, 42 + 30))
TUNE = True

affichage = Affichage(outdir="./exports/w46/adhd", show=False)
grid = dict(
    lr=[1e-4, 5e-4, 1e-3, 5e-3],
    wd=[5e-4, 1e-3, 5e-3],
    num_layers=[1, 2],
    batch_size=[32],
    dropout=[0.5, 0.65],
    hid_dim=[64, 128, 256],
)
gnn_grid = {**grid, "tmphn_config.mlp_dim": [32, 64, 128]}
hybrid_grid = {
    **gnn_grid,
    "tmphn_config.connectome_dim": [32, 64, 128, 256],
    "tmphn_config.fusion": ["concat", "gate"],
    "tmphn_config.branch_dropout": [0.0, 0.2, 0.4],
    "tmphn_config.aux_weight": [0.0, 0.2, 0.5],
    "tmphn_config.node_features": ["fc", "identity"],
}
adhd_runs, adhd_searches = [], []
for k, a in enumerate(atlas):
    pp = Preprocess(n_rois=rois[k], normalize="minmax")
    nodes, edges, y, errors = pp.from_node_features_to_graph_dataset(folder_name, a)
    data_list = pp.get_graph_dataset_v2(nodes, edges, y)
    dataset = GraphDataset(
        root=f"{folder_name}{a}", data_list=data_list, force_reload=False
    )
    params = Params(
        method="H-MPHN",
        dataset=a,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        M=3,
        Mlst=[3, 3],
        num_layers=2,
        hid_dim=128,
        epochs=250,
        lr=5e-4,
        wd=5e-4,
        dropout=0.65,
        train_ratio=0.6,
        valid_ratio=0.2,
        seed=42,
        device="cuda",
        batch_size=32,
        tmphn_config=TMPHNConfig(
            pool="mean",
            norm="rms",
            project_input=True,
            hyperedges="neighborhood",
            strategy="topk",
            checkpoint=True,
            chunk_size=2_000_000,
            keep_on_device=True,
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
        monitor="roc_auc",
        params_dir="./params/adhd_hybrid",
        class_weight="balanced",
        patience=None,
    )
    for method in methods:
        if method.startswith("H-"):
            search = hybrid_grid
        elif method in ("GATConv", "R4"):
            search = gnn_grid
        else:
            search = grid
        if "Spectral" in method or "Spatial" in method:
            search = {**search, "batch_size": [4]}
        if TUNE or not evaluation.has_saved(method):
            evaluation.tune_and_evaluate(
                dataset,
                method,
                search,
                seeds=seeds,
                maxiter=100,
                search_epochs=100,
                search_seeds=[42, 43, 44],
            )
        else:
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
    affichage.report(
        evaluation.runs, name=f"adhd_{a.lower()}", searches=evaluation.searches
    )
    adhd_runs += evaluation.runs
    adhd_searches += evaluation.searches

adhd_contrasts = affichage.contrast_table(
    adhd_runs, contrasts, metrics=("roc_auc", "balanced_accuracy")
)
print(affichage.paper_table(adhd_runs, "roc_auc"))
print(adhd_contrasts[adhd_contrasts.metric == "roc_auc"].round(4).to_string())
affichage.export_excel(
    "adhd_all.xlsx",
    runs=adhd_runs,
    searches=adhd_searches,
    sheets={
        "auc_table": affichage.paper_table(adhd_runs, "roc_auc"),
        "bacc_table": affichage.paper_table(adhd_runs, "balanced_accuracy"),
        "contrasts": adhd_contrasts,
        "diagnostics": diagnostics_df(adhd_runs),
        "significance": affichage.significance_table(
            adhd_runs, "roc_auc", reference="GATConv"
        ),
    },
)
print("END ADHD")


# NOTE: --------------------> HCP
ROOT = "./data/"
names = ["HCPGender", "HCPAge", "HCPTask"]
methods = ["H-MPHN", "T-MPHN", "GATConv", "R4"]
seeds = list(range(42, 42 + 30))
TUNE = False

affichage = Affichage(outdir="./exports/w46/hcp", show=False)
grid = dict(
    lr=[1e-4, 3e-4, 1e-3],
    wd=[1e-4, 1e-3, 1e-2],
    num_layers=[2],
    batch_size=[32, 64],
    dropout=[0.5, 0.65],
    hid_dim=[64, 128, 256],
)
gnn_grid = {**grid, "tmphn_config.mlp_dim": [64, 128]}
hybrid_grid = {
    **gnn_grid,
    "tmphn_config.connectome_dim": [64, 128, 256],
    "tmphn_config.fusion": ["concat", "gate"],
    "tmphn_config.branch_dropout": [0.0, 0.2, 0.4],
    "tmphn_config.aux_weight": [0.0, 0.2],
}
hcp_runs, hcp_searches = [], []
for name in names:
    dataset = NeuroGraphDataset(root=ROOT, name=name)
    params = Params(
        method="H-MPHN",
        dataset=name,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        M=3,
        Mlst=[3, 3],
        num_layers=2,
        hid_dim=128,
        epochs=250,
        lr=5e-4,
        wd=5e-4,
        dropout=0.65,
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
        monitor="accuracy",
        params_dir="./params/hcp_hybrid",
        patience=None,
    )
    for method in methods:
        if method.startswith("H-"):
            search = hybrid_grid
        elif method in ("GATConv", "R4"):
            search = gnn_grid
        else:
            search = grid
        if TUNE or not evaluation.has_saved(method):
            evaluation.tune_and_evaluate(
                dataset,
                method,
                search,
                seeds=seeds,
                maxiter=20,
                search_epochs=50,
                search_seeds=[42],
            )
        else:
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
    affichage.report(
        evaluation.runs, name=f"hcp_{name.lower()}", searches=evaluation.searches
    )
    hcp_runs += evaluation.runs
    hcp_searches += evaluation.searches

hcp_contrasts = affichage.contrast_table(
    hcp_runs, contrasts, metrics=("accuracy", "roc_auc")
)
print(affichage.summary_text(hcp_runs, metrics=("accuracy", "roc_auc", "f1")))
print(hcp_contrasts[hcp_contrasts.metric == "accuracy"].round(4).to_string())
affichage.export_excel(
    "hcp_all.xlsx",
    runs=hcp_runs,
    searches=hcp_searches,
    sheets={
        "accuracy_table": affichage.paper_table(hcp_runs, "accuracy", percent=True),
        "auc_table": affichage.paper_table(hcp_runs, "roc_auc"),
        "contrasts": hcp_contrasts,
        "diagnostics": diagnostics_df(hcp_runs),
        "significance": affichage.significance_table(
            hcp_runs, "accuracy", reference="GATConv"
        ),
    },
)
print("END HCP")


# NOTE: --------------------> ALL DATASETS
affichage = Affichage(outdir="./exports/w46", show=False)
all_runs = adhd_runs + hcp_runs
affichage.export_excel(
    "hybrid_all.xlsx",
    runs=all_runs,
    searches=adhd_searches + hcp_searches,
    sheets={
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "accuracy_table": affichage.paper_table(all_runs, "accuracy"),
        "bacc_table": affichage.paper_table(all_runs, "balanced_accuracy"),
        "contrasts": affichage.contrast_table(
            all_runs, contrasts, metrics=("roc_auc", "accuracy", "balanced_accuracy")
        ),
        "diagnostics": diagnostics_df(all_runs),
    },
)
print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
print("END")
