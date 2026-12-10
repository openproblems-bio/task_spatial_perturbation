import json
import math
from pathlib import Path
import sys

import anndata as ad

## VIASH START
par = {
    "input_solution": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/solution.anndata.zarr",
    "input_prediction": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/prediction.anndata.zarr",
    "output": "score.json",
}
meta = {
    "name": "pearson_delta",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import apply_cli_overrides, evaluate_predictions  # noqa: E402

par = apply_cli_overrides(par)

solution = ad.read_zarr(par["input_solution"])
prediction = ad.read_zarr(par["input_prediction"])
scores = evaluate_predictions(solution, prediction, metrics_to_compute=("pearson_delta",))

val = float(scores["pearson_delta"])
out = {
    "dataset_id": str(prediction.uns["dataset_id"]),
    "normalization_id": str(prediction.uns["normalization_id"]),
    "method_id": str(prediction.uns["method_id"]),
    "metric_ids": ["pearson_delta"],
    # Emit strict RFC 8259 JSON (`null` when reliability < 0.8 gates out pearson_delta)
    # so Nextflow's JsonSlurper can parse score.json without failing on bare `NaN`.
    "metric_values": [val if math.isfinite(val) else None],
}
Path(par["output"]).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
