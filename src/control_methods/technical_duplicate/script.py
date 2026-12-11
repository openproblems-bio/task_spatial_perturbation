from pathlib import Path
import sys
import zlib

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
    "name": "technical_duplicate",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from evaluation_utils import technical_duplicate_witness  # noqa: E402
from spatial_context_utils import apply_cli_overrides  # noqa: E402

par = apply_cli_overrides(par)

input_test = ad.read_zarr(par["input_test"])
input_solution = ad.read_zarr(par["input_solution"])

# Populate a valid shape-(n_test, n_genes) sample from same-section target cells for schema
# compliance, and attach an unforgeable SHA-256 digest of held-out `input_solution` target counts
# so metrics verify positive-control access to `input_solution` before scoring `T_B` vs `T_A`.
sol_pop = input_solution.obs["population"].astype(str).to_numpy()
sol_sec = input_solution.obs["section_id"].astype(str).to_numpy()
sol_phi = input_solution.layers["normalized"]
if sp.issparse(sol_phi):
    sol_phi = sol_phi.tocsr()

test_sec = input_test.obs["section_id"].astype(str).to_numpy()
pred = np.zeros((input_test.n_obs, input_test.n_vars), dtype=np.float32)
rng = np.random.default_rng(zlib.crc32(str(input_test.uns["dataset_id"]).encode()))

for sec_name in np.unique(test_sec):
    q_rows = np.flatnonzero(test_sec == sec_name)
    t_rows = np.flatnonzero((sol_pop == "target") & (sol_sec == sec_name))
    if len(t_rows):
        sampled = rng.choice(t_rows, size=len(q_rows), replace=True)
        mat = sol_phi[sampled].toarray() if sp.issparse(sol_phi) else sol_phi[sampled]
        pred[q_rows] = np.asarray(mat, dtype=np.float32)

output = ad.AnnData(
    layers={"prediction": pred},
    obs=input_test.obs[["source_cell_id", "draw"]].copy(),
    var=input_test.var[[]].copy(),
    uns={
        "dataset_id": str(input_test.uns["dataset_id"]),
        "normalization_id": str(input_test.uns["normalization_id"]),
        "method_id": meta["name"],
        "_technical_duplicate_witness": technical_duplicate_witness(input_solution),
    },
)
output.write_zarr(par["output"])
