import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data, InMemoryDataset

FEATURES = ("ppr", "adjacency")


def connectivity(
    A: np.ndarray, features: str = "ppr", alpha: float = 0.15
) -> np.ndarray:
    """N x N node-similarity matrix of a graph, the counterpart of an FC matrix.

    ppr       : personalized PageRank alpha (I - (1 - alpha) D^-1/2 A D^-1/2)^-1,
                rescaled to a unit diagonal like a correlation matrix
    adjacency : A + I
    """
    n = len(A)
    A = A.astype(np.float64)
    if features == "adjacency":
        return A + np.eye(n)
    if features != "ppr":
        raise ValueError(f"features must be one of {FEATURES}")
    deg = A.sum(1)
    d = np.divide(1.0, np.sqrt(deg), out=np.zeros(n), where=deg > 0)
    P = alpha * np.linalg.inv(np.eye(n) - (1 - alpha) * (d[:, None] * A * d[None, :]))
    s = np.sqrt(np.diag(P))
    return P / np.outer(s, s)


def snap_graph(
    edges, size: int, features: str = "ppr", alpha: float = 0.15
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """One SNAP edge list -> (x of shape (size, size), edge_index, nodes kept, nodes in graph).

    Nodes are ranked by degree (ties by id) and the `size` best are kept, so node k is the
    k-th most connected node in every graph. Smaller graphs are zero-padded with isolated nodes.
    """
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    nodes, e = np.unique(e, return_inverse=True)
    e = e.reshape(-1, 2)
    n = len(nodes)
    A = np.zeros((n, n), dtype=bool)
    A[e[:, 0], e[:, 1]] = True
    A[e[:, 1], e[:, 0]] = True
    keep = np.lexsort((np.arange(n), -A.sum(1)))[:size]
    A = A[np.ix_(keep, keep)]
    k = len(keep)
    x = np.zeros((size, size), dtype=np.float32)
    x[:k, :k] = connectivity(A, features, alpha)
    edge_index = np.stack(np.nonzero(A))
    return x, edge_index, k, n


class SNAPDataset(InMemoryDataset):
    """SNAP graph classification benchmark as fixed-size graphs, like NeuroGraph HCP.

    Expects one folder per dataset with `*_edges.json` ({graph id: [[u, v], ...]}) and
    `*_target.csv` (columns id, target), e.g. ./data/snap/deezer_ego_nets/.

    Every graph has `max_nodes` nodes (or the size of the largest graph if smaller): the
    highest-degree nodes are kept and smaller graphs are padded. x is the N x N `features`
    matrix and edge_index the original edges, so x.shape[1] == num_nodes as for the
    brain datasets, and ResidualGNNs, the hybrids and the tensor models run unchanged.

    root       : dataset folder
    name       : short name used in tables and file names (default: folder name)
    features   : "ppr" or "adjacency" (see `connectivity`)
    max_nodes  : nodes kept per graph
    max_graphs : stratified subsample of graphs (None = all). x is dense, so the full Reddit
                    Threads (203,088 graphs of up to 97 nodes) needs about 7.6 GB of memory
    alpha      : PageRank teleport probability
    seed       : seed of the subsample
    """

    def __init__(
        self,
        root: str,
        name: Optional[str] = None,
        features: str = "ppr",
        max_nodes: int = 100,
        max_graphs: Optional[int] = None,
        alpha: float = 0.15,
        seed: int = 42,
        force_reload: bool = False,
    ):
        if features not in FEATURES:
            raise ValueError(f"features must be one of {FEATURES}")
        self.name = name or os.path.basename(os.path.normpath(root))
        self.features = features
        self.max_nodes = max_nodes
        self.max_graphs = max_graphs
        self.alpha = alpha
        self.seed = seed
        self.edges_file = self.find(root, "*edges.json")
        self.target_file = self.find(root, "*target*.csv")
        super().__init__(root, force_reload=force_reload)
        self.load(self.processed_paths[0])

    @staticmethod
    def find(root: str, pattern: str) -> str:
        files = sorted(glob.glob(os.path.join(root, pattern)))
        if len(files) != 1:
            raise FileNotFoundError(f"expected one {pattern} in {root}, found {files}")
        return os.path.basename(files[0])

    @property
    def raw_dir(self) -> str:
        return self.root

    @property
    def raw_file_names(self) -> List[str]:
        return [self.edges_file, self.target_file]

    @property
    def processed_file_names(self) -> List[str]:
        graphs = self.max_graphs or "all"
        return [
            f"{self.name}_{self.features}_n{self.max_nodes}_g{graphs}_s{self.seed}.pt"
        ]

    def download(self):
        raise FileNotFoundError(f"missing {self.raw_file_names} in {self.root}")

    def select(self, targets: Dict[int, int]) -> np.ndarray:
        ids = np.array(sorted(targets))
        if not self.max_graphs or self.max_graphs >= len(ids):
            return ids
        y = np.array([targets[i] for i in ids])
        keep, _ = train_test_split(
            ids, train_size=self.max_graphs, stratify=y, random_state=self.seed
        )
        return np.sort(keep)

    def process(self):
        with open(self.raw_paths[0]) as f:
            edges = json.load(f)
        df = pd.read_csv(self.raw_paths[1], sep=None, engine="python")
        targets = dict(zip(df["id"].astype(int), df["target"].astype(int)))
        ids = self.select(targets)
        largest = max(len(np.unique(np.asarray(edges[str(i)]))) for i in ids)
        size = min(self.max_nodes, largest)
        data_list = []
        for i in ids:
            x, edge_index, k, n = snap_graph(
                edges[str(i)], size, self.features, self.alpha
            )
            data_list.append(
                Data(
                    x=torch.from_numpy(x),
                    edge_index=torch.from_numpy(edge_index).long(),
                    y=torch.tensor([targets[i]], dtype=torch.long),
                    num_nodes=size,
                    num_real_nodes=torch.tensor([k]),
                    num_graph_nodes=torch.tensor([n]),
                    graph_id=torch.tensor([int(i)]),
                )
            )
        self.save(data_list, self.processed_paths[0])

    def summary(self) -> pd.Series:
        data = self._data if hasattr(self, "_data") else self.data
        size = int(self[0].num_nodes)
        real = data.num_real_nodes.view(-1).float()
        orig = data.num_graph_nodes.view(-1).float()
        y = data.y.view(-1)
        return pd.Series(
            {
                "dataset": self.name,
                "graphs": len(self),
                "nodes_per_graph": size,
                "mean_graph_nodes": round(orig.mean().item(), 1),
                "max_graph_nodes": int(orig.max().item()),
                "mean_real_nodes": round(real.mean().item(), 1),
                "truncated_graphs": round((orig > size).float().mean().item(), 3),
                "positive_rate": round(y.float().mean().item(), 3),
                "features": self.features,
            }
        )
