import gc
import os
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from tabicl import TabICLRegressor
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "n_components": 50,
    "max_context": 50000,
    "n_estimators": 8,
    "batch_size": 4,
    "predict_rows": 8192,
    "seed": 0,
}
meta = {
    "name": "tabicl_composition",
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
    row_normalize,
    train_validation_split,
)

BAKED_CKPT = Path("/opt/tabicl/tabicl-regressor-v2-20260212.ckpt")


def principal_axes(x: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and leading principal axes (rows) matching SCOPE `baselines.principal_axes`."""
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = (centered.T @ centered) / max(len(x) - 1, 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1][: min(n_components, *x.shape)]
    return mean, vectors[:, order].T


def make_tabicl_regressor(seed: int, n_estimators: int, batch_size: int) -> TabICLRegressor:
    kwargs: dict[str, object] = {
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "kv_cache": True,
        "random_state": seed,
    }
    env_path = os.environ.get("TABICL_MODEL_PATH")
    if env_path:
        kwargs["model_path"] = env_path
        kwargs["allow_auto_download"] = not Path(env_path).is_file()
    elif BAKED_CKPT.is_file():
        kwargs["model_path"] = str(BAKED_CKPT)
        kwargs["allow_auto_download"] = False
    if "TABICL_CHECKPOINT_VERSION" in os.environ:
        kwargs["checkpoint_version"] = os.environ["TABICL_CHECKPOINT_VERSION"]
    return TabICLRegressor(**kwargs)


def release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


par = apply_cli_overrides(par)
seed = int(par["seed"])
n_components = int(par["n_components"])
max_context = int(par["max_context"])
n_estimators = int(par["n_estimators"])
batch_size = int(par["batch_size"])
predict_rows = int(par["predict_rows"])

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

focal_ct = str(train.uns["query_cell_type"])
tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
of_type = tr_ct == focal_ct
tr_phi = (
    train.layers["normalized"].tocsr()
    if sp.issparse(train.layers["normalized"])
    else sp.csr_matrix(train.layers["normalized"])
)
y_src = (
    test.layers["normalized"].toarray().astype(np.float64)
    if sp.issparse(test.layers["normalized"])
    else np.asarray(test.layers["normalized"], dtype=np.float64)
)

ct_names = sorted(set(tr_ct))
ct_codes = pd.Categorical(tr_ct, categories=ct_names).codes.astype(np.int32)
onehot = sp.csr_matrix(
    (np.ones(len(ct_codes), dtype=np.float32), (np.arange(len(ct_codes)), ct_codes)),
    shape=(len(ct_codes), len(ct_names)),
)

train_g = build_section_training_graph("delaunay200", tr_xy, tr_sec)
weights_g = row_normalize(train_g)
candidates = np.flatnonzero(of_type & (np.diff(train_g.indptr) > 0))

if len(candidates) == 0:
    pred = y_src.astype(np.float32)
else:
    tr_idx, _ = train_validation_split(candidates, seed)
    rng = np.random.default_rng(seed)
    context = np.sort(rng.choice(tr_idx, size=min(max_context, len(tr_idx)), replace=False))

    x_ctx = (weights_g[context] @ onehot).toarray().astype(np.float64)
    y_ctx = tr_phi[context].toarray().astype(np.float64)

    y_mean, y_axes = principal_axes(y_ctx, n_components)
    scores = (y_ctx - y_mean) @ y_axes.T
    features = np.asarray(x_ctx, dtype=np.float32)

    # Deduplicate own source neighborhoods across stacked anchor draws
    te_src_ids = test.obs["source_cell_id"].astype(str).to_numpy()
    te_sec = test.obs["section_id"].astype(str).to_numpy()
    _, first_pos = np.unique(te_src_ids, return_index=True)
    first_pos = np.sort(first_pos)
    src_pos_map = pd.Series(np.arange(len(first_pos), dtype=np.int64), index=te_src_ids[first_pos])
    src_inv = src_pos_map.loc[te_src_ids].to_numpy(dtype=np.int64)

    own_rows_uniq = refill_query_neighborhoods(
        "delaunay200",
        np.asarray(test.obsm["spatial_source"], dtype=np.float64)[first_pos],
        te_sec[first_pos],
        tr_xy,
        tr_sec,
        of_type,
    )
    tgt_rows = refill_query_neighborhoods(
        "delaunay200",
        test.obsm["spatial"],
        te_sec,
        tr_xy,
        tr_sec,
        of_type,
    )
    defined_uniq = np.diff(own_rows_uniq.indptr) > 0
    defined = defined_uniq[src_inv]

    own_feat = (row_normalize(own_rows_uniq) @ onehot).toarray().astype(np.float32)
    tgt_feat = (row_normalize(tgt_rows) @ onehot).toarray().astype(np.float32)
    stacked = np.vstack([own_feat, tgt_feat])
    predicted = np.empty((len(stacked), len(y_axes)), dtype=np.float32)

    for k in range(len(y_axes)):
        model = make_tabicl_regressor(seed, n_estimators, batch_size).fit(features, scores[:, k])
        if predict_rows <= 0 or len(stacked) <= predict_rows:
            predicted[:, k] = np.asarray(model.predict(stacked), dtype=np.float32)
        else:
            for row in range(0, len(stacked), predict_rows):
                predicted[row : row + predict_rows, k] = np.asarray(
                    model.predict(stacked[row : row + predict_rows]),
                    dtype=np.float32,
                )
        del model
        release_gpu_memory()

    y_mean32, y_axes32 = y_mean.astype(np.float32), y_axes.astype(np.float32)
    genes = y_mean32 + predicted @ y_axes32
    n_uniq = len(own_feat)
    own_pred = genes[:n_uniq][src_inv]
    tgt_pred = genes[n_uniq:]
    shift = tgt_pred.astype(np.float64) - own_pred.astype(np.float64)
    shift[~defined] = 0.0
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
