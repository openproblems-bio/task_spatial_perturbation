from pathlib import Path
import sys

import anndata as ad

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

from context_shift_models import predict_tabicl_shift  # noqa: E402
from spatial_context_utils import apply_cli_overrides, write_prediction  # noqa: E402

par = apply_cli_overrides(par)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

pred = predict_tabicl_shift(
    train,
    test,
    feature_mode="composition",
    n_components=int(par["n_components"]),
    max_context=int(par["max_context"]),
    n_estimators=int(par["n_estimators"]),
    batch_size=int(par["batch_size"]),
    predict_rows=int(par["predict_rows"]),
    seed=int(par["seed"]),
)
write_prediction(test, pred, meta["name"], par["output"])
