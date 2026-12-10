from pathlib import Path
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "input_solution": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/solution.anndata.zarr",
    "output": "prediction.anndata.zarr",
}
meta = {
    "name": "no_change",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

# TODO(lower-bound-control): Confirm with the OpenProblems team whether `no_change` stays in
# `control_methods/` (anchoring scaled score = 0 at zero predicted shift, with pearson_delta = 0.0)
# or moves to `methods/` next to a weaker permuted-cell floor.

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import apply_cli_overrides  # noqa: E402

par = apply_cli_overrides(par)

input_test = ad.read_zarr(par["input_test"])
phi = input_test.layers["normalized"]
pred = phi.toarray().astype(np.float32) if sp.issparse(phi) else np.asarray(phi, dtype=np.float32)

output = ad.AnnData(
    layers={"prediction": pred},
    obs=input_test.obs[["source_cell_id", "draw"]].copy(),
    var=input_test.var[[]].copy(),
    uns={
        "dataset_id": str(input_test.uns["dataset_id"]),
        "normalization_id": str(input_test.uns["normalization_id"]),
        "method_id": meta["name"],
    },
)
output.write_zarr(par["output"])
