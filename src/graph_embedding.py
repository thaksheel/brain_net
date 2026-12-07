import copy
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from types import SimpleNamespace
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base_trainer import BaseTrainer, params_to_dict
from .config import TTV
from .scoring import RunResult, Scoring

EMBEDDINGS = {
    "NetLSD": ("netlsd", "NetLSD"),
    "FGSD": ("fgsd", "FGSD"),
    "GeoScattering": ("geoscattering", "GeoScattering"),
    "FEATHER": ("feathergraph", "FeatherGraph"),
}
EMBEDDING_METHODS = tuple(EMBEDDINGS)


def karateclub_model(method: str, **kwargs):
    """Karate Club estimator with its default hyperparameters (the Karate Club paper setting).

    If the full package cannot be imported (gensim, pygsp, ... missing), the four graph
    embedding modules are imported on their own, so `pip install --no-deps karateclub tqdm`
    is enough and the package's pinned dependencies stay out of the training environment.
    """
    module, cls = EMBEDDINGS[method]
    try:
        import karateclub

        if hasattr(karateclub, cls):
            return getattr(karateclub, cls)(**kwargs)
    except ImportError:
        pass
    package = sys.modules.get("karateclub")
    root = list(getattr(package, "__path__", None) or [])
    if not root:
        spec = importlib.util.find_spec("karateclub")
        if spec is None:
            raise ImportError(
                "karateclub is not installed: pip install --no-deps karateclub tqdm"
            )
        root = list(spec.submodule_search_locations)
    for name, path in (
        ("karateclub", root),
        (
            "karateclub.graph_embedding",
            [os.path.join(p, "graph_embedding") for p in root],
        ),
    ):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = path
            sys.modules[name] = stub
    return getattr(
        importlib.import_module(f"karateclub.graph_embedding.{module}"), cls
    )(**kwargs)


def relabel(edges) -> nx.Graph:
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    nodes, e = np.unique(e, return_inverse=True)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    graph.add_edges_from(e.reshape(-1, 2).tolist())
    return graph


def snap_graphs(dataset, graphs: str = "full") -> List[nx.Graph]:
    """NetworkX graphs of a SNAPDataset, in dataset order.

    full      : the original graphs from the raw edge list (Karate Club paper setting)
    truncated : the graphs the GNNs see (max_nodes highest-degree nodes), largest
                connected component, since GeoScattering needs connected graphs
    """
    data = dataset._data if hasattr(dataset, "_data") else dataset.data
    if graphs == "full":
        with open(dataset.raw_paths[0]) as f:
            edges = json.load(f)
        return [relabel(edges[str(i)]) for i in data.graph_id.view(-1).tolist()]
    if graphs != "truncated":
        raise ValueError("graphs must be 'full' or 'truncated'")
    out = []
    for d in dataset:
        graph = relabel(d.edge_index.t().cpu().numpy())
        graph = graph.subgraph(max(nx.connected_components(graph), key=len))
        out.append(nx.convert_node_labels_to_integers(graph))
    return out


class EmbeddingBaseline:
    """Whole-graph embeddings (Karate Club) + logistic regression, on the pipeline's splits.

    Each embedding is computed once per dataset and cached next to the processed dataset.
    Runs use BaseTrainer.split with the same params and seeds as the GNN runs, so results
    are paired with them. The classifier is fit on the training split; when several C
    values are given, the one with the best validation `monitor` is kept (one "epoch" per C).

    params       : the Params of the GNN runs (dataset, num_classes, ratios)
    C            : inverse regularization strengths; (1.0,) is the Karate Club paper setting
    class_weight : None or "balanced"
    scale        : standardize the embedding before the classifier
    graphs       : "full" or "truncated" (see snap_graphs)
    """

    def __init__(
        self,
        params,
        monitor: str = "roc_auc",
        C: Sequence[float] = (1.0,),
        class_weight=None,
        scale: bool = True,
        graphs: str = "full",
        verbose: bool = True,
    ):
        self.params = params
        self.monitor = monitor
        self.C = tuple(C)
        self.class_weight = class_weight
        self.scale = scale
        self.graphs = graphs
        self.verbose = verbose
        self.runs: List[RunResult] = []
        self._graphs: Dict[int, List[nx.Graph]] = {}

    def cache_path(self, dataset, method: str) -> str:
        stem = os.path.splitext(dataset.processed_file_names[0])[0]
        return os.path.join(dataset.processed_dir, f"{stem}_{method}_{self.graphs}.npz")

    def embed(self, dataset, method: str) -> Tuple[np.ndarray, float]:
        path = self.cache_path(dataset, method)
        if os.path.exists(path):
            saved = np.load(path)
            return saved["Z"], float(saved["seconds"])
        if id(dataset) not in self._graphs:
            self._graphs = {id(dataset): snap_graphs(dataset, self.graphs)}
        graphs = [g.copy() for g in self._graphs[id(dataset)]]
        start = time.perf_counter()
        model = karateclub_model(method)
        model.fit(graphs)
        Z = np.nan_to_num(np.asarray(model.get_embedding(), dtype=np.float64))
        seconds = time.perf_counter() - start
        np.savez(path, Z=Z, seconds=seconds)
        if self.verbose:
            print(
                f"[{self.params.dataset}|{method}] embedding {Z.shape} in {seconds:.1f}s"
            )
        return Z, seconds

    def classifier(self, C: float):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight=self.class_weight)
        return make_pipeline(StandardScaler(), clf) if self.scale else clf

    def run(self, dataset, method: str, seed: int) -> RunResult:
        Z, embed_seconds = self.embed(dataset, method)
        data = dataset._data if hasattr(dataset, "_data") else dataset.data
        y = data.y.view(-1).cpu().numpy().astype(np.int64)
        params = copy.deepcopy(self.params)
        params.method, params.seed = method, seed
        split = BaseTrainer.split(SimpleNamespace(params=params), y, seed)
        scoring = Scoring(params.num_classes, self.monitor)
        epochs, tests, fits = [], [], []
        for k, C in enumerate(self.C, start=1):
            t0 = time.perf_counter()
            clf = self.classifier(C).fit(Z[split.train], y[split.train])
            duration = time.perf_counter() - t0
            outputs = TTV(
                **{
                    s: (
                        y[idx],
                        np.log(np.clip(clf.predict_proba(Z[idx]), 1e-12, None)),
                        None,
                    )
                    for s, idx in (
                        ("train", split.train),
                        ("val", split.val),
                        ("test", split.test),
                    )
                }
            )
            epochs.append(
                scoring.score_epoch(
                    k, method, str(params.dataset), seed, duration, outputs
                )
            )
            tests.append(outputs.test)
            fits.append(clf)
        best = scoring.best(epochs)
        i = epochs.index(best)
        lr = fits[i][-1] if self.scale else fits[i]
        run_params = params_to_dict(params)
        run_params.update(
            C=self.C[i],
            embedding_dim=int(Z.shape[1]),
            embed_time=embed_seconds,
            graphs=self.graphs,
            num_params=int(lr.coef_.size + lr.intercept_.size),
        )
        return RunResult(
            dataset=str(params.dataset),
            method=method,
            seed=seed,
            epochs=epochs,
            best=best,
            y_true=np.asarray(tests[i][0]),
            y_prob=scoring.probabilities(tests[i][1]),
            run_time=embed_seconds + sum(e.duration for e in epochs),
            params=run_params,
        )

    def evaluate(
        self,
        dataset,
        methods: Sequence[str] = EMBEDDING_METHODS,
        seeds: Iterable[int] = (42,),
    ) -> List[RunResult]:
        seeds = list(seeds)
        runs = []
        for method in methods:
            for i, seed in enumerate(seeds):
                run = self.run(dataset, method, seed)
                run.run = i
                runs.append(run)
                if self.verbose:
                    b, m = run.best, self.monitor
                    print(
                        f"[{run.dataset}|{method}] run {i + 1}/{len(seeds)} seed={seed} "
                        f"C={run.params['C']} val_{m}={b.metric(m, 'val'):.4f} "
                        f"test_{m}={b.metric(m, 'test'):.4f} test_acc={b.accuracy.test:.4f}"
                    )
        self.runs.extend(runs)
        return runs
