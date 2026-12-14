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
}
meta = {
    "name": "mean_shift",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import apply_cli_overrides, to_phi  # noqa: E402

par = apply_cli_overrides(par)

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

tgt_ctx = str(train.uns["target_context"])
median_total = float(train.uns["median_total"])

tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ctx = train.obs["context"].astype(str).to_numpy()
in_target = tr_ctx == tgt_ctx
annotated_rest = (~in_target) & (tr_ctx != "unannotated")

tr_counts = train.layers["counts"].tocsr() if sp.issparse(train.layers["counts"]) else sp.csr_matrix(train.layers["counts"])
te_counts = test.layers["counts"].toarray().astype(np.float64) if sp.issparse(test.layers["counts"]) else np.asarray(test.layers["counts"], dtype=np.float64)
te_sec = test.obs["section_id"].astype(str).to_numpy()

pred = np.empty((test.n_obs, test.n_vars), dtype=np.float32)
for sec in np.unique(te_sec):
    here = tr_sec == sec
    t_mean = np.asarray(tr_counts[here & in_target].mean(axis=0)).ravel()
    r_mean = np.asarray(tr_counts[here & annotated_rest].mean(axis=0)).ravel()
    delta = np.log2((t_mean + 1e-8) / (r_mean + 1e-8))
    rows = te_sec == sec
    shifted = np.clip((te_counts[rows] + 1.0) * (2.0**delta) - 1.0, 0.0, None)
    pred[rows] = to_phi(shifted, median_total)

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
