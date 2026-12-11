from pathlib import Path
import random
import sys
import tempfile

import anndata as ad
import numpy as np
import scipy.sparse as sp
import steamboat
from steamboat.dataset import SteamboatDataset
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "max_epoch": 10000,
    "seed": 0,
}
meta = {
    "name": "steamboat",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import (  # noqa: E402
    CHUNK,
    apply_cli_overrides,
    build_section_training_graph,
    refill_query_neighborhoods,
    row_normalize,
)


def adjacency_tensor(graph: sp.csr_matrix, k: int = 8) -> torch.Tensor:
    n = graph.shape[0]
    degree = np.diff(graph.indptr)
    focal = np.repeat(np.arange(n)[:, None], k, axis=1)
    neighbor = focal.copy()
    valid = np.arange(k)[None, :] < degree[:, None]
    neighbor[valid] = graph.indices
    return torch.from_numpy(
        np.stack([neighbor.ravel(), focal.ravel(), valid.ravel().astype(np.int64)])
    )


@torch.no_grad()
def key_embeddings(model, phi: sp.csr_matrix, device: torch.device) -> np.ndarray:
    parts = []
    for start in range(0, phi.shape[0], 100_000):
        x = torch.from_numpy(phi[start : start + 100_000].toarray().astype(np.float32)).to(device)
        parts.append((model.spatial_gather.k_local(x) / phi.shape[1]).cpu().numpy())
    return np.concatenate(parts)


@torch.no_grad()
def reconstruct_rows(model, y_mat: np.ndarray, weights: sp.csr_matrix, keys: np.ndarray, device: torch.device) -> np.ndarray:
    out = np.empty_like(y_mat, dtype=np.float32)
    mean_key = weights @ keys
    gather = model.spatial_gather
    for start in range(0, len(y_mat), CHUNK):
        sl = slice(start, start + CHUNK)
        y = torch.from_numpy(y_mat[sl]).to(device)
        mk = torch.from_numpy(mean_key[sl].astype(np.float32)).to(device)
        q = gather.q(y) / y.shape[1]
        score = gather.w_ego(gather.score_intrinsic(q, q)) + q * mk
        attn = score / (score.sum(dim=-1, keepdim=True) + 1e-9)
        out[sl] = gather.v(attn).cpu().numpy()
    return out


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

focal_ct = str(train.uns["query_cell_type"])
cap = float(train.uns["knn8_cap_um"])
tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
of_type = tr_ct == focal_ct
tr_phi = train.layers["normalized"].tocsr() if sp.issparse(train.layers["normalized"]) else sp.csr_matrix(train.layers["normalized"])

train_g = build_section_training_graph("knn8", tr_xy, tr_sec, cap=cap)
data = []
for sec in sorted(set(tr_sec)):
    cells = np.flatnonzero(tr_sec == sec)
    if not len(cells):
        continue
    x_sec = torch.from_numpy(tr_phi[cells].toarray().astype(np.float32)).to(device)
    adj_sec = adjacency_tensor(train_g[cells][:, cells], k=8).to(device)
    data.append({"X": x_sec, "adj": adj_sec, "regional_Xs": [], "regional_adjs": []})

dataset = SteamboatDataset(data, sparse_graph=True)
model = steamboat.Steamboat(list(train.var_names.astype(str)), n_heads=50, n_scales=2).to(device)

with tempfile.TemporaryDirectory() as log_dir:
    model.fit(
        dataset,
        entry_masking_rate=0.1,
        feature_masking_rate=0.1,
        device=str(device),
        opt=torch.optim.Adam,
        opt_args={"lr": 0.1},
        loss_fun=torch.nn.MSELoss(reduction="sum"),
        max_epoch=int(par["max_epoch"]),
        stop_eps=1e-4,
        stop_tol=200,
        log_dir=log_dir,
        report_per=100,
    )

del data, dataset
if device.type == "cuda":
    torch.cuda.empty_cache()

keys = key_embeddings(model, tr_phi, device)
te_sec = test.obs["section_id"].astype(str).to_numpy()
y_src = test.layers["normalized"].toarray().astype(np.float32) if sp.issparse(test.layers["normalized"]) else np.asarray(test.layers["normalized"], dtype=np.float32)

own_rows = row_normalize(
    refill_query_neighborhoods("knn8", test.obsm["spatial_source"], te_sec, tr_xy, tr_sec, of_type, cap=cap)
)
tgt_rows = row_normalize(
    refill_query_neighborhoods("knn8", test.obsm["spatial"], te_sec, tr_xy, tr_sec, of_type, cap=cap)
)

own_rec = reconstruct_rows(model, y_src, own_rows, keys, device)
tgt_rec = reconstruct_rows(model, y_src, tgt_rows, keys, device)
pred = (y_src + tgt_rec - own_rec).astype(np.float32)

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
