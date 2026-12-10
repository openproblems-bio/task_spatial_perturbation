from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "seed": 0,
}
meta = {
    "name": "ridge_composition",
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
    train_validation_split,
)

ALPHAS = np.logspace(-5, 2, 15)


class Moments:
    def __init__(self, n_features: int, n_targets: int):
        self.n = 0
        self.x = np.zeros(n_features, dtype=np.float64)
        self.y = np.zeros(n_targets, dtype=np.float64)
        self.yy = np.zeros(n_targets, dtype=np.float64)
        self.xx = np.zeros((n_features, n_features), dtype=np.float64)
        self.xy = np.zeros((n_features, n_targets), dtype=np.float64)

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self.n += len(x)
        self.x += x.sum(axis=0)
        self.y += y.sum(axis=0)
        self.yy += (y**2).sum(axis=0)
        self.xx += x.T @ x
        self.xy += x.T @ y


def fit_ridge_coefficients(tr: Moments, val: Moments) -> np.ndarray:
    mean_x, mean_y = tr.x / tr.n, tr.y / tr.n
    cov = tr.xx / tr.n - np.outer(mean_x, mean_x)
    scale = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    scale[scale < 1e-8] = 1.0
    cov = cov / np.outer(scale, scale)
    cross = (tr.xy / tr.n - np.outer(mean_x, mean_y)) / scale[:, None]
    values, vectors = np.linalg.eigh(cov)
    projected = vectors.T @ cross

    n = val.n
    v_mean_x = (val.x / n - mean_x) / scale
    v_xx = (
        val.xx / n
        - np.outer(val.x / n, mean_x)
        - np.outer(mean_x, val.x / n)
        + np.outer(mean_x, mean_x)
    ) / np.outer(scale, scale)
    v_xy = (val.xy / n - np.outer(mean_x, val.y / n)) / scale[:, None] - np.outer(v_mean_x, mean_y)
    v_yy = val.yy / n - 2.0 * mean_y * (val.y / n) + mean_y**2
    rot_xx = vectors.T @ v_xx @ vectors
    rot_xy = vectors.T @ v_xy

    errors = [
        float((v_yy - 2.0 * (w * rot_xy).sum(axis=0) + (w * (rot_xx @ w)).sum(axis=0)).mean())
        for w in (projected / (np.clip(values, 0.0, None) + a)[:, None] for a in ALPHAS)
    ]
    best = int(np.argmin(errors))
    weights = vectors @ (projected / (np.clip(values, 0.0, None) + ALPHAS[best])[:, None])
    return weights / scale[:, None]


par = apply_cli_overrides(par)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

focal_ct = str(train.uns["query_cell_type"])
tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
of_type = tr_ct == focal_ct
tr_phi = train.layers["normalized"].tocsr() if sp.issparse(train.layers["normalized"]) else sp.csr_matrix(train.layers["normalized"])

ct_names = sorted(set(tr_ct))
ct_codes = pd.Categorical(tr_ct, categories=ct_names).codes.astype(np.int32)
onehot = sp.csr_matrix(
    (np.ones(len(ct_codes), dtype=np.float32), (np.arange(len(ct_codes)), ct_codes)),
    shape=(len(ct_codes), len(ct_names)),
)

train_g = build_section_training_graph("delaunay200", tr_xy, tr_sec)
weights_g = row_normalize(train_g)
candidates = np.flatnonzero(of_type & (np.diff(train_g.indptr) > 0))
tr_idx, val_idx = train_validation_split(candidates, int(par["seed"]))

moments = []
for split_rows in (tr_idx, val_idx):
    m = Moments(len(ct_names), train.n_vars)
    for start in range(0, len(split_rows), CHUNK):
        ch = split_rows[start : start + CHUNK]
        x_ch = (weights_g[ch] @ onehot).toarray().astype(np.float64)
        y_ch = tr_phi[ch].toarray().astype(np.float64)
        m.add(x_ch, y_ch)
    moments.append(m)
coef = fit_ridge_coefficients(*moments)

te_sec = test.obs["section_id"].astype(str).to_numpy()
own_rows = refill_query_neighborhoods(
    "delaunay200", test.obsm["spatial_source"], te_sec, tr_xy, tr_sec, of_type
)
tgt_rows = refill_query_neighborhoods(
    "delaunay200", test.obsm["spatial"], te_sec, tr_xy, tr_sec, of_type
)
defined = np.diff(own_rows.indptr) > 0

own_pred = (row_normalize(own_rows) @ onehot).toarray().astype(np.float64) @ coef
tgt_pred = (row_normalize(tgt_rows) @ onehot).toarray().astype(np.float64) @ coef
shift = tgt_pred - own_pred
shift[~defined] = 0.0

y_src = test.layers["normalized"].toarray().astype(np.float64) if sp.issparse(test.layers["normalized"]) else np.asarray(test.layers["normalized"], dtype=np.float64)
pred = (y_src + shift).astype(np.float32)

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
