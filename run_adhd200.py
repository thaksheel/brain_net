import os

os.environ.setdefault("MPLBACKEND", "Agg")

from src import ADHD200Dataset, Affichage, Evaluation, Params, TMPHNConfig
from src.hybrid import diagnostics_df, final_contrasts

ROOT = "./data/adhd200/"
OUT = "./exports/W51/adhd200"
PARAMS_DIR = "./exports/params"

atlases = ["Schaefer100", "AAL116", "PP264"]
methods = [
    "GATConv",
    "T-Spectral",
    "T-MPHN",
    "H-MPHN",
    "T-Spatial",
    "H-Spectral",
    "H-Spatial",
]
dense = ("T-Spectral", "T-Spatial", "H-Spectral", "H-Spatial")
dense_batch_size = 4
seeds = list(range(42, 42 + 10))
TUNE = True

contrasts = [c for c in final_contrasts() if c[1] in methods and c[2] in methods]
metrics = (
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "f1",
    "sensitivity",
    "specificity",
)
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

affichage = Affichage(outdir=OUT, show=False)
all_runs, all_searches = [], []
for atlas in atlases:
    dataset = ADHD200Dataset(
        ROOT, atlas, density=0.05, normalize="minmax", force_reload=True
    )
    print(dataset.summary().to_string())
    params = Params(
        method="H-MPHN",
        dataset=atlas,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        M=3,
        Mlst=[3, 3],
        num_layers=2,
        hid_dim=128,
        epochs=150,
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
        params_dir=PARAMS_DIR,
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
        if method in dense:
            search = {**search, "batch_size": [dense_batch_size]}
        if TUNE or not evaluation.has_saved(method):
            evaluation.tune_and_evaluate(
                dataset,
                method,
                search,
                seeds=seeds,
                maxiter=30,
                search_epochs=50,
                search_seeds=[42],
            )
        else:
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
    affichage.report(
        evaluation.runs, name=f"adhd200_{atlas.lower()}", searches=evaluation.searches
    )
    all_runs += evaluation.runs
    all_searches += evaluation.searches

adhd_contrasts = affichage.contrast_table(
    all_runs, contrasts, metrics=("roc_auc", "accuracy")
)
print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
print(adhd_contrasts[adhd_contrasts.metric == "roc_auc"].round(4).to_string())
affichage.export_excel(
    "adhd200_all.xlsx",
    runs=all_runs,
    searches=all_searches,
    sheets={
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "accuracy_table": affichage.paper_table(all_runs, "accuracy"),
        "contrasts": adhd_contrasts,
        "diagnostics": diagnostics_df(all_runs),
        "significance": affichage.significance_table(
            all_runs, "roc_auc", reference="GATConv"
        ),
    },
)
print("END ADHD-200")
