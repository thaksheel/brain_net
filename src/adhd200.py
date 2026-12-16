import glob
import os
import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset

ATLASES = {"Schaefer100": 100, "AAL116": 116, "PP264": 264}
FILE = re.compile(r"sub-(\d+)_.*atlas-([A-Za-z0-9]+)_")


def fc_graph(
    fc: np.ndarray, density: float = 0.05, normalize: Optional[str] = "minmax"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FC matrix -> (node features, edge_index, edge weights).

    The diagonal is set to 1 (fixes the AAL116 files) and NaNs to 0. Edges are the
    `density` fraction of region pairs with the highest correlation (NeuroGraph keeps 5%),
    in both directions. Node features are the FC rows, min-max scaled to [0, 1] per subject
    when normalize="minmax".
    """
    fc = np.nan_to_num(np.asarray(fc, dtype=np.float64))
    fc = (fc + fc.T) / 2
    np.fill_diagonal(fc, 1.0)
    n = len(fc)
    iu = np.triu_indices(n, k=1)
    k = max(1, int(round(density * len(iu[0]))))
    top = np.argsort(-fc[iu], kind="stable")[:k]
    src, dst = iu[0][top], iu[1][top]
    edge_index = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1)
    edge_attr = np.concatenate([fc[src, dst], fc[src, dst]])
    x = fc
    if normalize == "minmax":
        x = (fc - fc.min()) / max(fc.max() - fc.min(), 1e-12)
    elif normalize is not None:
        raise ValueError("normalize must be 'minmax' or None")
    return x.astype(np.float32), edge_index, edge_attr.astype(np.float32)


class ADHD200Dataset(InMemoryDataset):
    """ADHD-200 static FC graphs (fMRIPrep), one atlas per dataset.

    Expects root/graphs/<atlas>/*.pkl (one PyG Data per subject, x = Pearson FC) and
    root/labels.csv (IID, Diagnosis, fold). Only labelled subjects are kept (775); x is the
    N x N FC matrix as for the other brain datasets, and edges are re-thresholded with
    `fc_graph` instead of the fully connected edges stored in the files.

    root      : dataset folder (contains graphs/ and labels.csv)
    atlas     : "Schaefer100", "AAL116" or "PP264"
    density   : fraction of region pairs kept as edges
    normalize : "minmax" or None
    """

    def __init__(
        self,
        root: str,
        atlas: str,
        density: float = 0.05,
        normalize: Optional[str] = "minmax",
        force_reload: bool = False,
    ):
        if atlas not in ATLASES:
            raise ValueError(f"atlas must be one of {list(ATLASES)}")
        self.atlas = atlas
        self.density = density
        self.normalize = normalize
        super().__init__(root, force_reload=force_reload)
        self.load(self.processed_paths[0])

    @property
    def raw_dir(self) -> str:
        return self.root

    @property
    def raw_file_names(self) -> List[str]:
        return ["labels.csv", os.path.join("graphs", self.atlas)]

    @property
    def processed_file_names(self) -> List[str]:
        return [f"adhd200_{self.atlas}_d{self.density}_{self.normalize or 'raw'}.pt"]

    def download(self):
        raise FileNotFoundError(f"missing {self.raw_file_names} in {self.root}")

    def files(self) -> dict:
        out = {}
        for path in glob.glob(os.path.join(self.root, "graphs", self.atlas, "*.pkl")):
            m = FILE.search(os.path.basename(path))
            if m and m.group(2) == self.atlas:
                out[m.group(1).zfill(7)] = path
        return out

    def process(self):
        labels = pd.read_csv(os.path.join(self.root, "labels.csv"), dtype={"IID": str})
        labels["IID"] = labels["IID"].str.strip().str.zfill(7)
        files = self.files()
        missing = sorted(set(labels["IID"]) - set(files))
        if missing:
            print(
                f"[ADHD200|{self.atlas}] {len(missing)} labelled subjects without a graph: {missing[:5]}"
            )
        data_list = []
        for row in labels.itertuples(index=False):
            if row.IID not in files:
                continue
            g = torch.load(files[row.IID], weights_only=False, map_location="cpu")
            fc = g.x.detach().cpu().numpy()
            if fc.shape != (ATLASES[self.atlas],) * 2:
                raise ValueError(f"{files[row.IID]}: x has shape {fc.shape}")
            x, edge_index, edge_attr = fc_graph(fc, self.density, self.normalize)
            data_list.append(
                Data(
                    x=torch.from_numpy(x),
                    edge_index=torch.from_numpy(edge_index).long(),
                    edge_attr=torch.from_numpy(edge_attr),
                    y=torch.tensor([int(row.Diagnosis)], dtype=torch.long),
                    iid=torch.tensor([int(row.IID)]),
                    fold=torch.tensor([int(row.fold)]),
                    num_nodes=ATLASES[self.atlas],
                )
            )
        self.save(data_list, self.processed_paths[0])

    def summary(self) -> pd.Series:
        data = self._data if hasattr(self, "_data") else self.data
        y = data.y.view(-1)
        return pd.Series(
            {
                "dataset": self.atlas,
                "subjects": len(self),
                "rois": int(self[0].num_nodes),
                "edges_per_graph": int(self[0].edge_index.shape[1]),
                "adhd": int((y == 1).sum()),
                "controls": int((y == 0).sum()),
                "density": self.density,
                "normalize": self.normalize,
            }
        )
