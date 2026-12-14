from dataclasses import dataclass
from pathlib import Path
import random
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from spatial_gnn.models.gnn_model import GNN
from spatial_gnn.models.losses import WeightedL1Loss
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "epochs": 100,
    "seed": 0,
}
meta = {
    "name": "spatialprop",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import (  # noqa: E402
    apply_cli_overrides,
    build_section_training_graph,
    refill_query_neighborhoods,
)


def _ranges(start: np.ndarray, size: np.ndarray) -> np.ndarray:
    if not len(size):
        return np.empty(0, dtype=np.int64)
    shift = np.repeat(start - np.concatenate([[0], np.cumsum(size)[:-1]]), size)
    return np.arange(size.sum()) + shift


@dataclass
class Subgraphs:
    nodes: np.ndarray
    node_start: np.ndarray
    center: np.ndarray
    edges: np.ndarray
    edge_start: np.ndarray

    def __len__(self) -> int:
        return len(self.center)

    def sizes(self) -> np.ndarray:
        return np.diff(self.node_start)

    def batch(self, rows: np.ndarray):
        sizes = self.sizes()[rows]
        node_idx = _ranges(self.node_start[rows], sizes)
        offset = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        edge_sizes = np.diff(self.edge_start)[rows]
        edge_idx = _ranges(self.edge_start[rows], edge_sizes)
        edges = self.edges[:, edge_idx] + np.repeat(offset, edge_sizes)
        return self.nodes[node_idx], edges, np.repeat(np.arange(len(rows)), sizes), self.center[rows]


def extract_subgraphs(graph: sp.csr_matrix, centers: np.ndarray, excluded: np.ndarray | None = None) -> Subgraphs:
    n = graph.shape[0]
    binary = sp.csr_matrix((np.ones(graph.nnz, dtype=np.int32), graph.indices, graph.indptr), shape=graph.shape)
    with_self = (binary + sp.identity(n, dtype=np.int32, format="csr")).tocsr()
    reach = (with_self[centers] @ with_self).tocsr()
    reach.sort_indices()
    owner = np.repeat(np.arange(len(centers)), np.diff(reach.indptr))
    nodes = reach.indices.astype(np.int64)
    if excluded is not None:
        keep = (~excluded[nodes]) | (nodes == centers[owner])
        owner, nodes = owner[keep], nodes[keep]
    sizes = np.bincount(owner, minlength=len(centers))
    node_start = np.concatenate([[0], np.cumsum(sizes)])
    keys = owner * n + nodes
    center = np.searchsorted(keys, np.arange(len(centers)) * n + centers) - node_start[:-1]

    degree = np.diff(with_self.indptr)[nodes]
    edge_owner = np.repeat(owner, degree)
    neighbor = with_self.indices[_ranges(with_self.indptr[nodes].astype(np.int64), degree)]
    local_u = np.repeat(np.arange(len(nodes)) - node_start[owner], degree)
    wanted = edge_owner * n + neighbor
    pos = np.minimum(np.searchsorted(keys, wanted), max(len(keys) - 1, 0))
    found = (len(keys) > 0) & (keys[pos] == wanted)
    local_v = pos[found] - node_start[edge_owner[found]]
    edges = np.stack([local_u[found], local_v]) if found.any() else np.empty((2, 0), dtype=np.int64)
    edge_start = np.concatenate([[0], np.cumsum(np.bincount(edge_owner[found], minlength=len(centers)))])
    return Subgraphs(nodes, node_start, center, edges, edge_start)


def training_centers(tr_sec: np.ndarray, tr_ct: np.ndarray, train_g: sp.csr_matrix, center_seed: int = 444) -> np.ndarray:
    binary = sp.csr_matrix((np.ones(train_g.nnz, dtype=np.int32), train_g.indices, train_g.indptr), shape=train_g.shape)
    centers = []
    for sec in sorted(set(tr_sec)):
        cells = np.flatnonzero(tr_sec == sec)
        chosen = []
        for ct in sorted(set(tr_ct[cells])):
            np.random.seed(center_seed)
            pool = cells[tr_ct[cells] == ct]
            chosen.append(np.random.choice(pool, min(100, len(pool)), replace=False))
        chosen = np.concatenate(chosen)
        one_hop = binary[chosen]
        aug = np.unique(np.concatenate([chosen, one_hop.indices, (one_hop @ binary).indices]))
        centers.append(np.concatenate([chosen, aug]))
    return np.concatenate(centers)


par = apply_cli_overrides(par)
seed = int(par["seed"])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

n_genes = train.n_vars
focal_ct = str(train.uns["query_cell_type"])
tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
of_type = tr_ct == focal_ct
tr_phi = train.layers["normalized"].tocsr() if sp.issparse(train.layers["normalized"]) else sp.csr_matrix(train.layers["normalized"])

phi_total = np.asarray(tr_phi.sum(axis=1)).ravel().astype(np.float64)
inv_scale = np.divide(float(n_genes), phi_total, out=np.zeros_like(phi_total), where=phi_total > 0).astype(np.float32)
scaled_sparse = (sp.diags(inv_scale) @ tr_phi).tocsr()

expression = torch.empty((train.n_obs, n_genes), dtype=torch.float32, device=device)
for s in range(0, train.n_obs, 100_000):
    expression[s : s + 100_000] = torch.from_numpy(scaled_sparse[s : s + 100_000].toarray().astype(np.float32)).to(device)

train_g = build_section_training_graph("delaunay200", tr_xy, tr_sec)
centers = training_centers(tr_sec, tr_ct, train_g)
sub = extract_subgraphs(train_g, centers)
usable = np.flatnonzero(sub.sizes() > 4)


def make_batch(subgraphs: Subgraphs, rows: np.ndarray, expr_tensor: torch.Tensor):
    nodes, edges, membership, center = subgraphs.batch(rows)
    x = expr_tensor[torch.from_numpy(nodes).to(device)].clone()
    starts = np.concatenate([[0], np.cumsum(subgraphs.sizes()[rows])[:-1]])
    x[torch.from_numpy(starts + center).to(device)] = 0.0
    return {
        "x": x,
        "edge_index": torch.from_numpy(edges).to(device),
        "batch": torch.from_numpy(membership).to(device),
        "center_cell_idx": torch.from_numpy(center).to(device),
    }


ct_names = sorted(set(tr_ct))
model = GNN(
    hidden_channels=64,
    input_dim=n_genes,
    output_dim=n_genes,
    inject_dim=0,
    method="GIN",
    pool="center",
    num_layers=2,
    celltypes_to_index={name: i for i, name in enumerate(ct_names)},
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = WeightedL1Loss(zero_weight=1, nonzero_weight=10, residual_penalty=1e-3)
rng = np.random.default_rng(seed)

for _epoch in range(int(par["epochs"])):
    model.train()
    order = rng.permutation(usable)
    for first in range(0, len(order), 512):
        rows = order[first : first + 512]
        if len(rows) < 2:
            continue
        target = expression[torch.from_numpy(centers[rows]).to(device)]
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_expression(**make_batch(sub, rows, expression), ct_logits=None)
        loss = criterion(out, target)
        loss.backward()
        optimizer.step()

# Inference under `refill`: append unique `(section_id, x, y)` target anchor virtual nodes to
# the refilled non-focal Delaunay graph so `extract_subgraphs` extracts exact 2-hop subgraphs!
non_focal_g = build_section_training_graph("delaunay200", tr_xy, tr_sec, excluded=of_type)
te_sec = test.obs["section_id"].astype(str).to_numpy()
te_xy = np.asarray(test.obsm["spatial"], dtype=np.float64)[:, :2]

anchor_keys = pd.DataFrame({"sec": te_sec, "x": te_xy[:, 0], "y": te_xy[:, 1]})
uniq_df = anchor_keys.drop_duplicates().reset_index(drop=True)
key_map = pd.Series(np.arange(len(uniq_df), dtype=np.int64), index=pd.MultiIndex.from_frame(uniq_df))
inv_idx = key_map.loc[pd.MultiIndex.from_frame(anchor_keys)].to_numpy()

n_tr = train.n_obs
n_uniq = len(uniq_df)
focal_edges = refill_query_neighborhoods(
    "delaunay200",
    uniq_df[["x", "y"]].to_numpy(dtype=np.float64),
    uniq_df["sec"].to_numpy(dtype=str),
    tr_xy,
    tr_sec,
    of_type,
)
u_virt = np.repeat(np.arange(n_tr, n_tr + n_uniq, dtype=np.int64), np.diff(focal_edges.indptr))
v_kept = focal_edges.indices.astype(np.int64)

nf_coo = non_focal_g.tocoo()
comb_r = np.concatenate([nf_coo.row, u_virt, v_kept])
comb_c = np.concatenate([nf_coo.col, v_kept, u_virt])
combined_g = sp.csr_matrix(
    (np.ones(len(comb_r), dtype=np.float32), (comb_r, comb_c)),
    shape=(n_tr + n_uniq, n_tr + n_uniq),
)
combined_g.sum_duplicates()
combined_g.data[:] = 1.0
combined_g.setdiag(0)
combined_g.eliminate_zeros()
combined_g.sort_indices()

padded_expr = torch.cat(
    [expression, torch.zeros((n_uniq, n_genes), dtype=torch.float32, device=device)], dim=0
)
excl_ext = np.concatenate([of_type, np.ones(n_uniq, dtype=bool)])
virt_centers = np.arange(n_tr, n_tr + n_uniq, dtype=np.int64)

model.eval()
parts = []
with torch.no_grad():
    for start in range(0, len(virt_centers), 20_000):
        sub_q = extract_subgraphs(combined_g, virt_centers[start : start + 20_000], excluded=excl_ext)
        for rows in np.array_split(np.arange(len(sub_q)), max(1, len(sub_q) // 2048)):
            parts.append(model.forward_expression(**make_batch(sub_q, rows, padded_expr), ct_logits=None).cpu().numpy())
uniq_pred = np.concatenate(parts, axis=0)

te_phi = test.layers["normalized"]
te_phi_sum = np.asarray(te_phi.sum(axis=1)).ravel().astype(np.float32)
scale = (te_phi_sum / float(n_genes))[:, None]
pred = (uniq_pred[inv_idx] * scale).astype(np.float32)

output = ad.AnnData(
    layers={"prediction": pred},
    obs=test.obs[["source_cell_id", "draw"]].copy(),
    var=test.var[[]].copy(),
    uns={
        "dataset_id": str(test.uns["dataset_id"]),
        "normalization_id": str(test.uns["normalization_id"]),
        "method_id": meta["name"],
    },
)
output.write_zarr(par["output"])
