from pathlib import Path
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "min_cells": 30,
}
meta = {
    "name": "ct_mean_shift",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import apply_cli_overrides  # noqa: E402

par = apply_cli_overrides(par)

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

focal_ct = str(train.uns["query_cell_type"])
src_ctx = str(train.uns["source_context"])
tgt_ctx = str(train.uns["target_context"])
min_cells = int(par["min_cells"])

tr_ct = train.obs["cell_type"].astype(str).to_numpy()
tr_ctx = train.obs["context"].astype(str).to_numpy()
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_phi = train.layers["normalized"].tocsr() if sp.issparse(train.layers["normalized"]) else sp.csr_matrix(train.layers["normalized"])

other_cts = sorted(set(tr_ct) - {focal_ct})


def shifts_in_mask(where: np.ndarray) -> list[np.ndarray]:
    out = []
    for ct in other_cts:
        m_s = where & (tr_ct == ct) & (tr_ctx == src_ctx)
        m_t = where & (tr_ct == ct) & (tr_ctx == tgt_ctx)
        if int(m_s.sum()) >= min_cells and int(m_t.sum()) >= min_cells:
            ms = np.asarray(tr_phi[m_s].mean(axis=0)).ravel()
            mt = np.asarray(tr_phi[m_t].mean(axis=0)).ravel()
            out.append(mt - ms)
    return out


te_sec = test.obs["section_id"].astype(str).to_numpy()
te_phi = test.layers["normalized"].toarray().astype(np.float64) if sp.issparse(test.layers["normalized"]) else np.asarray(test.layers["normalized"], dtype=np.float64)
test_sections = sorted(set(te_sec))

sec_deltas: dict[str, np.ndarray] = {}
for sec in test_sections:
    s_list = shifts_in_mask(tr_sec == sec)
    if s_list:
        sec_deltas[sec] = np.mean(s_list, axis=0)

fallback = None
if len(sec_deltas) < len(test_sections):
    if sec_deltas:
        fallback = np.mean(list(sec_deltas.values()), axis=0)
    else:
        pooled = shifts_in_mask(np.ones(train.n_obs, dtype=bool))
        fallback = np.mean(pooled, axis=0) if pooled else np.zeros(train.n_vars, dtype=np.float64)

pred = np.empty((test.n_obs, test.n_vars), dtype=np.float32)
for sec in test_sections:
    delta = sec_deltas.get(sec, fallback)
    rows = te_sec == sec
    pred[rows] = np.clip(te_phi[rows] + delta, 0.0, None).astype(np.float32)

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
