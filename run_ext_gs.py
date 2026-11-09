"""NOTE: testing if grid search was the source of lower performance on ADHD"""

from src import (
    Affichage,
    Evaluation,
    GridSearchParams,
    Params,
    TMPHNConfig,
    Preprocess,
    GraphDataset,
)

# NOTE: --------------------> ADHD
atlas = ["AAL116"]
rois = [116]
folder_name = "D:/datasets/hcp_data/"
folder_name = "./data/adhd/"
methods = ["T-MPHN", "GATConv"]
seeds = list(range(42, 42 + 10))
TUNE = True

affichage = Affichage(outdir="./exports/w45/test", show=False)
grid = GridSearchParams(
    lr=[1e-4, 5e-4, 1e-3, 5e-3],
    wd=[5e-4, 1e-3, 5e-3, 1e-2],
    num_layers=[2],
    batch_size=[32],
    dropout=[0.5, 0.65, 0.75],
    hid_dim=[64, 128],
)
all_runs = []
for k, a in enumerate(atlas):
    pp = Preprocess(n_rois=rois[k], normalize="minmax")
    nodes, edges, y, errors = pp.from_node_features_to_graph_dataset(folder_name, a)
    data_list = pp.get_graph_dataset_v2(nodes, edges, y)
    dataset = GraphDataset(
        root=f"{folder_name}{a}", data_list=data_list, force_reload=False
    )
    params = Params(
        method="T-MPHN",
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
            keep_on_device=True,
        ),
    )
    evaluation = Evaluation(
        params,
        task="graph",
        monitor="roc_auc",
        params_dir="./params/adhd",
        class_weight="balanced",
    )
    for method in methods:
        if TUNE or not evaluation.has_saved(method):
            evaluation.tune_and_evaluate(
                dataset,
                method,
                grid,
                seeds=seeds,
                maxiter=60,
                search_epochs=100,
                search_seeds=[42, 43, 44],
            )
        else:
            evaluation.evaluate_saved(dataset, method, seeds=seeds)
    affichage.report(
        evaluation.runs, name=f"adhd_{a.lower()}", searches=evaluation.searches
    )
    all_runs += evaluation.runs

print(affichage.paper_table(all_runs, "roc_auc"))
affichage.export_excel(
    "adhd_all.xlsx",
    runs=all_runs,
    sheets={
        "auc_table": affichage.paper_table(all_runs, "roc_auc"),
        "bacc_table": affichage.paper_table(all_runs, "balanced_accuracy"),
        "significance": affichage.significance_table(all_runs, "roc_auc"),
    },
)
print("END")
