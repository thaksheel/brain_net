from typing import Dict, List, Optional, Sequence, Tuple, Literal
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .thgnn.layers import TMPHNLayer, global_pool, normalize

ABLATIONS: Dict[str, Dict] = {
    "R0": dict(conv="gat", connectome=True, pool="all", head="mlp"),
    "R1": dict(conv="gat", connectome=False, pool="all", head="mlp"),
    "R2": dict(conv="gat", connectome=True, pool="last", head="mlp"),
    "R3": dict(conv="gat", connectome=True, pool="all", head="linear"),
    "R4": dict(conv="none", connectome=True, pool="all", head="mlp"),
    "T0": dict(conv="tmphn", connectome=False, pool="last", head="linear"),
    "T1": dict(conv="tmphn", connectome=False, pool="all", head="linear"),
    "T2": dict(conv="tmphn", connectome=False, pool="all", head="mlp"),
    "T3": dict(conv="tmphn", connectome=True, pool="all", head="mlp"),
    "T3-pair": dict(
        conv="tmphn",
        connectome=True,
        pool="all",
        head="mlp",
        params={"Mlst": [2, 2], "tmphn_config.hyperedges": "edges"},
    ),
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("raw connectome (GAT)", "R1", "R0"),
    ("pool every layer (GAT)", "R2", "R0"),
    ("MLP head (GAT)", "R3", "R0"),
    ("GAT layers over connectome MLP", "R4", "R0"),
    ("pool every layer (T-MPHN)", "T0", "T1"),
    ("MLP head (T-MPHN)", "T1", "T2"),
    ("raw connectome (T-MPHN)", "T2", "T3"),
    ("T-MPHN layers over connectome MLP", "R4", "T3"),
    ("T-MPHN vs GAT, same skeleton", "R0", "T3"),
    ("higher order M=3 vs pairwise M=2", "T3-pair", "T3"),
    ("check: skeleton R0 vs ResidualGNNs", "GATConv", "R0"),
    ("check: skeleton T0 vs T-MPHN", "T-MPHN", "T0"),
]


def ablation_table() -> pd.DataFrame:
    rows = []
    for name, spec in ABLATIONS.items():
        rows.append(
            {
                "variant": name,
                "conv": spec["conv"],
                "connectome": spec["connectome"],
                "pool": spec["pool"] if spec["conv"] != "none" else "-",
                "head": spec["head"],
                "overrides": str(spec.get("params", "")),
            }
        )
    return pd.DataFrame(rows)


def residual_mlp(in_dim: int, hidden: int, num_classes: int, dropout: float = 0.5):
    half = max(hidden // 2, 1)
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, half),
        nn.BatchNorm1d(half),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(half, half),
        nn.BatchNorm1d(half),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(half, num_classes),
    )


class AblationGNN(nn.Module):
    """Shared skeleton for the ResidualGNNs vs T-MPHN ablation.

    conv       : "gat" (ResidualGNNs layers, tanh), "tmphn" (T-MPHN layers) or "none"
    connectome : FC upper triangle (BatchNorm) sent straight to the classifier
    pool       : mean pool of "all" layers concatenated, or of the "last" layer only
    head       : "mlp" (ResidualGNNs: BatchNorm on pooled + 3-layer MLP) or "linear"
    """

    def __init__(
        self,
        num_features: int,
        num_nodes: int,
        num_classes: int,
        conv: Literal["gat", "tmphn", "none"] = "gat",
        pool: Literal["all", "last"] = "all",
        head: Literal["mlp", "linear"] = "mlp",
        connectome: bool = True,
        num_layers: int = 2,
        hid_dim: int = 64,
        mlp_dim: int = 64,
        Mlst: Sequence[int] = (3, 3),
        dropout: float = 0.5,
        combine: str = "concat",
        norm: str = "rms",
        project_input: bool = True,
        chunk_size: Optional[int] = None,
        checkpoint: bool = False,
    ):
        super().__init__()
        if conv not in ("gat", "tmphn", "none"):
            raise ValueError("conv must be 'gat', 'tmphn' or 'none'")
        if pool not in ("all", "last") or head not in ("mlp", "linear"):
            raise ValueError("pool must be 'all'/'last' and head 'mlp'/'linear'")
        if conv == "none" and not connectome:
            raise ValueError("conv='none' needs the connectome input")
        if connectome and num_features != num_nodes:
            raise ValueError("the connectome input needs square FC features")
        self.conv = conv
        self.connectome = connectome
        self.pool = pool
        self.norm = norm
        self.num_nodes = num_nodes
        self.Mlst = [int(M) for M in Mlst]
        depth = 0 if conv == "none" else num_layers
        self.input_proj = None
        self.layers = nn.ModuleList()
        if conv == "gat":
            dims = [num_features] + [hid_dim] * depth
            self.layers.extend(GATConv(dims[l], dims[l + 1]) for l in range(depth))
        elif conv == "tmphn":
            if len(self.Mlst) != depth:
                raise ValueError("len(Mlst) must equal num_layers")
            if project_input:
                self.input_proj = nn.Linear(num_features, hid_dim)
            dims = [hid_dim if project_input else num_features] + [hid_dim] * depth
            self.layers.extend(
                TMPHNLayer(
                    dims[l], dims[l + 1], combine, dropout, norm, chunk_size, checkpoint
                )
                for l in range(depth)
            )
        pooled = hid_dim * (depth if pool == "all" else min(depth, 1))
        flat = num_nodes * (num_nodes - 1) // 2 if connectome else 0
        if connectome:
            rows, cols = torch.triu_indices(num_nodes, num_nodes, offset=1)
            self.register_buffer("triu", rows * num_nodes + cols, persistent=False)
            self.bn_connectome = nn.BatchNorm1d(flat)
        self.bn_pooled = nn.BatchNorm1d(pooled) if head == "mlp" and pooled else None
        if head == "mlp":
            self.classifier = residual_mlp(flat + pooled, mlp_dim, num_classes)
        else:
            self.classifier = nn.Linear(flat + pooled, num_classes)

    def forward(self, batch) -> torch.Tensor:
        x, num_graphs = batch.x, batch.num_graphs
        h = x if self.input_proj is None else normalize(self.input_proj(x), self.norm)
        outs = []
        for l, layer in enumerate(self.layers):
            if self.conv == "gat":
                h = layer(h, batch.edge_index).tanh()
            else:
                terms = batch.terms[l]
                if terms.M != self.Mlst[l]:
                    raise ValueError(
                        f"layer {l} expects M={self.Mlst[l]}, got M={terms.M}"
                    )
                h = layer(h, terms)
            outs.append(h)
        parts = []
        if self.connectome:
            if x.shape[0] != num_graphs * self.num_nodes:
                raise ValueError("the connectome input needs the same ROIs per graph")
            fc = x.reshape(num_graphs, -1)[:, self.triu]
            parts.append(self.bn_connectome(fc))
        if outs:
            kept = outs if self.pool == "all" else outs[-1:]
            pooled = torch.cat(
                [global_pool(o, batch.batch, num_graphs, "mean") for o in kept], dim=-1
            )
            parts.append(pooled if self.bn_pooled is None else self.bn_pooled(pooled))
        return F.log_softmax(self.classifier(torch.cat(parts, dim=-1)), dim=-1)
