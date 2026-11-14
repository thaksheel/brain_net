import copy
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ablation import residual_mlp
from .thgnn.layers import global_pool

BACKBONES = {"MPHN": "T-MPHN", "Spectral": "T-Spectral", "Spatial": "T-Spatial"}

VARIANTS: Dict[str, Dict] = {
    "H0": dict(project=False, fusion="concat", drop=False, aux=False, nodes="fc"),
    "H1": dict(project=True, fusion="concat", drop=False, aux=False, nodes="fc"),
    "H2": dict(project=True, fusion="gate", drop=False, aux=False, nodes="fc"),
    "H3": dict(project=True, fusion="gate", drop=True, aux=False, nodes="fc"),
    "H4": dict(project=True, fusion="gate", drop=True, aux=True, nodes="fc"),
    "H5": dict(project=True, fusion="gate", drop=True, aux=True, nodes="identity"),
}

HYBRIDS: Dict[str, Dict] = {f"H-{b}": dict(backbone=m) for b, m in BACKBONES.items()}
HYBRIDS.update(
    {
        f"{v}-{b}": dict(backbone=m, **spec)
        for v, spec in VARIANTS.items()
        for b, m in BACKBONES.items()
    }
)


def hybrid_switches(method: str, cfg) -> Dict:
    """Switch values of a hybrid method; H-* reads them all from tmphn_config."""
    spec = HYBRIDS[method]
    dim = getattr(cfg, "connectome_dim", 128)
    if "project" not in spec:
        return dict(
            connectome_dim=dim,
            fusion=getattr(cfg, "fusion", "gate"),
            branch_dropout=getattr(cfg, "branch_dropout", 0.3),
            aux_weight=getattr(cfg, "aux_weight", 0.3),
            node_features=getattr(cfg, "node_features", "fc"),
        )
    return dict(
        connectome_dim=dim if spec["project"] else 0,
        fusion=spec["fusion"],
        branch_dropout=getattr(cfg, "branch_dropout", 0.3) if spec["drop"] else 0.0,
        aux_weight=getattr(cfg, "aux_weight", 0.3) if spec["aux"] else 0.0,
        node_features=spec["nodes"],
    )


def design_contrasts(backbone: str = "MPHN") -> List[Tuple[str, str, str]]:
    h = {v: f"{v}-{backbone}" for v in VARIANTS}
    return [
        ("check: H0 vs naive hybrid T3", "T3", h["H0"]),
        ("connectome projection", h["H0"], h["H1"]),
        ("gated fusion", h["H1"], h["H2"]),
        ("branch dropout", h["H2"], h["H3"]),
        ("auxiliary loss", h["H3"], h["H4"]),
        ("identity node features", h["H4"], h["H5"]),
    ] + [(f"{v} vs connectome MLP", "R4", name) for v, name in h.items()]


def final_contrasts(backbones: Sequence[str] = tuple(BACKBONES)) -> List[Tuple]:
    rows = []
    for b in backbones:
        name, initial = f"H-{b}", BACKBONES[b]
        rows += [
            (f"{name} vs ResidualGNNs", "GATConv", name),
            (f"{name} vs connectome MLP", "R4", name),
            (f"{name} vs initial {initial}", initial, name),
        ]
    if "MPHN" in backbones:
        rows.append(("H-MPHN vs naive hybrid T3", "T3", "H-MPHN"))
    return rows


def diagnostics_df(runs) -> pd.DataFrame:
    rows = [
        {
            "dataset": r.dataset,
            "method": r.method,
            "run": r.run,
            **r.params["diagnostics"],
        }
        for r in runs
        if "diagnostics" in r.params
    ]
    return pd.DataFrame(rows)


class HybridTHGNN(nn.Module):
    """Connectome MLP (ResidualGNNs readout) fused with a THGNN branch.

    connectome : FC upper triangle -> BatchNorm -> optional projection to connectome_dim
    graph      : node features -> backbone.embed -> mean pool
    fusion     : "concat" or "gate" (g * connectome + (1 - g) * graph, per dimension)
    branch_dropout : training-time probability of zeroing a subject's connectome branch
    aux_weight : weight of an auxiliary loss on the graph branch alone (training only)
    node_features  : "fc" (FC rows) or "identity" (one-hot ROI, a learned ROI embedding)
    """

    def __init__(
        self,
        backbone: nn.Module,
        backbone_name: str,
        num_nodes: int,
        hid_dim: int,
        num_classes: int,
        mlp_dim: int = 64,
        connectome_dim: int = 128,
        fusion: str = "gate",
        branch_dropout: float = 0.3,
        aux_weight: float = 0.3,
        node_features: str = "fc",
    ):
        super().__init__()
        if fusion not in ("concat", "gate"):
            raise ValueError("fusion must be 'concat' or 'gate'")
        if fusion == "gate" and not connectome_dim:
            raise ValueError("gated fusion needs connectome_dim > 0")
        if node_features not in ("fc", "identity"):
            raise ValueError("node_features must be 'fc' or 'identity'")
        self.backbone = backbone
        self.message_passing = backbone_name == "T-MPHN"
        self.num_nodes = num_nodes
        self.fusion = fusion
        self.branch_dropout = branch_dropout
        self.aux_weight = aux_weight
        self.node_features = node_features
        rows, cols = torch.triu_indices(num_nodes, num_nodes, offset=1)
        self.register_buffer("triu", rows * num_nodes + cols, persistent=False)
        flat = len(rows)
        self.bn_connectome = nn.BatchNorm1d(flat)
        self.project = nn.Linear(flat, connectome_dim) if connectome_dim else None
        c_dim = connectome_dim or flat
        if fusion == "gate":
            self.graph_proj = (
                nn.Linear(hid_dim, c_dim) if hid_dim != c_dim else nn.Identity()
            )
            self.gate = nn.Linear(2 * c_dim, c_dim)
            fused = c_dim
        else:
            fused = c_dim + hid_dim
        self.head = residual_mlp(fused, mlp_dim, num_classes)
        self.aux_head = nn.Linear(hid_dim, num_classes) if aux_weight > 0 else None
        self.aux_output: Optional[torch.Tensor] = None
        self.drop_branch: Optional[str] = None
        self.gates: Optional[List[torch.Tensor]] = None

    def node_inputs(self, batch):
        if self.node_features == "fc":
            return batch
        x = batch.x
        eye = torch.eye(self.num_nodes, device=x.device, dtype=x.dtype)
        batch = copy.copy(batch)
        if x.dim() == 2:
            batch.x = eye.repeat(batch.num_graphs, 1)
        else:
            batch.x = eye.expand(batch.num_graphs, -1, -1)
        return batch

    def graph_embedding(self, batch) -> torch.Tensor:
        batch = self.node_inputs(batch)
        if self.message_passing:
            h = self.backbone.embed(batch.x, batch.terms)
            return global_pool(h, batch.batch, batch.num_graphs, "mean")
        return self.backbone.embed(batch).mean(dim=1)

    def forward(self, batch) -> torch.Tensor:
        B = batch.num_graphs
        fc = batch.x.reshape(B, -1)
        if fc.shape[1] != self.num_nodes**2:
            raise ValueError("the hybrid needs square FC features with the same ROIs")
        c = self.bn_connectome(fc[:, self.triu])
        if self.project is not None:
            c = self.project(c)
        z = self.graph_embedding(batch)
        if self.training and self.branch_dropout > 0:
            keep = torch.rand(B, 1, device=c.device) >= self.branch_dropout
            c = c * keep.to(c.dtype)
        if self.drop_branch == "connectome":
            c = torch.zeros_like(c)
        if self.drop_branch == "graph":
            z = torch.zeros_like(z)
        self.aux_output = None
        if self.training and self.aux_head is not None:
            self.aux_output = F.log_softmax(self.aux_head(z), dim=-1)
        if self.fusion == "gate":
            zg = self.graph_proj(z)
            g = torch.sigmoid(self.gate(torch.cat([c, zg], dim=-1)))
            if self.gates is not None:
                self.gates.append(g.detach().mean())
            h = g * c + (1 - g) * zg
        else:
            h = torch.cat([c, z], dim=-1)
        return F.log_softmax(self.head(h), dim=-1)
