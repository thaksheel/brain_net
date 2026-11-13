from pathlib import Path

from src import Affichage, Evaluation, GraphDataset, Params, Preprocess, TMPHNConfig
from src.ablation import ABLATIONS, CONTRASTS, ablation_table

STAGE = "full"
folder_name = "./data/adhd/"
rois = {"Schaefer100": 100, "AAL116": 116, "PP264": 264}
CONFIRM = ["R0", "R1", "R4", "T0", "T3", "T3-pair"]

if STAGE == "screen":
    atlas = ["AAL116"]
    methods = list(ABLATIONS) + ["GATConv", "T-MPHN"]
    seeds = list(range(42, 42 + 10))
else:
    atlas = ["Schaefer100", "AAL116", "PP264"]
    methods = CONFIRM
    methods = list(ABLATIONS) + ["GATConv", "T-MPHN"]
    seeds = list(range(42, 42 + 30))
metrics = ("accuracy", "roc_auc", "f1", "sensitivity", "specificity")

affichage = Affichage(outdir=f"./exports/w45/ablation/adhd_{STAGE}", show=False)
all_runs = []
for a in atlas:
    pp = Preprocess(n_rois=rois[a], normalize="minmax")
    nodes, edges, y, errors = pp.from_node_features_to_graph_dataset(folder_name, a)
    data_list = pp.get_graph_dataset_v2(nodes, edges, y)
    dataset = GraphDataset(
        root=f"{folder_name}{a}", data_list=data_list, force_reload=False
    )

    params = Params(
        method="R0",
        dataset=a,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        M=3,
        Mlst=[3, 3],
        num_layers=2,
        hid_dim=64,
        epochs=150,
        lr=1e-3,
        wd=5e-3,
        dropout=0.5,
        train_ratio=0.7,
        valid_ratio=0.1,
        seed=42,
        device="cuda",
        batch_size=32,
        tmphn_config=TMPHNConfig(
            pool="mean",
            norm="rms",
            project_input=True,
            hyperedges="neighborhood",
            strategy="topk",
            checkpoint=False,
            chunk_size=None,
            keep_on_device=True,
            mlp_dim=64, 
        ),
    )
    evaluation = Evaluation(
        params,
        task="graph",
        monitor="roc_auc",
        params_dir="./params/ablation",
        class_weight="balanced",
    )
    all_runs += evaluation.compare(dataset, methods, seeds=seeds, use_saved=False)

contrasts = affichage.contrast_table(
    all_runs, CONTRASTS, metrics=("roc_auc", "balanced_accuracy")
)
print(affichage.summary_text(all_runs, metrics=metrics).to_string(index=False))
print(contrasts[contrasts.metric == "roc_auc"].round(4).to_string(index=False))

name = f"adhd_ablation_{STAGE}"
affichage.export_excel(
    f"{name}.xlsx",
    runs=all_runs,
    sheets={
        "design": ablation_table(),
        "contrasts": contrasts,
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "bacc_table": affichage.paper_table(all_runs, "balanced_accuracy"),
    },
)
affichage.plot_comparison(all_runs, "roc_auc", outname=f"{name}_auc.png")
affichage.plot_comparison(all_runs, "balanced_accuracy", outname=f"{name}_bacc.png")
affichage.plot_learning_curves(all_runs, "roc_auc", outname=f"{name}_curves.png")
affichage.plot_runtime(all_runs, log=True, outname=f"{name}_runtime.png")
print("END")
