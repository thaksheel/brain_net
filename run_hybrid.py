from src import Affichage, Evaluation, GraphDataset, Params, Preprocess, TMPHNConfig
from src.hybrid import diagnostics_df

folder_name = "./data/adhd/"
atlas = ["Schaefer100", "AAL116", "PP264"]
rois = [100, 116, 264]
methods = ["H-MPHN", "GATConv", "T-MPHN"]
seeds = list(range(42, 42 + 10))
contrasts = [
    ("H-MPHN vs ResidualGNNs", "GATConv", "H-MPHN"),
    ("H-MPHN vs T-MPHN", "T-MPHN", "H-MPHN"),
]
metrics = ("roc_auc", "accuracy", "f1", "sensitivity", "specificity")

affichage = Affichage(outdir="./exports/w46/hybrid", show=False)
all_runs = []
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
        epochs=150,
        lr=1e-3,
        wd=5e-3,
        dropout=0.5,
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
            keep_on_device=True,
            mlp_dim=64,
            connectome_dim=128,
            fusion="gate",
            branch_dropout=0.3,
            aux_weight=0.3,
            node_features="fc",
        ),
    )
    evaluation = Evaluation(
        params, task="graph", monitor="roc_auc", class_weight="balanced"
    )
    all_runs += evaluation.compare(dataset, methods, seeds=seeds, use_saved=False)

table = affichage.contrast_table(
    all_runs, contrasts, metrics=("roc_auc", "accuracy")
)
diagnostics = diagnostics_df(all_runs)
print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
print(table.round(4).to_string(index=False))
print(diagnostics.drop(columns="run").groupby(["dataset", "method"]).mean().round(4))

affichage.export_excel(
    "hybrid_adhd.xlsx",
    runs=all_runs,
    sheets={
        "contrasts": table,
        "diagnostics": diagnostics,
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
    },
)
affichage.plot_comparison(all_runs, "roc_auc", outname="hybrid_adhd_auc.png")
print("END")
