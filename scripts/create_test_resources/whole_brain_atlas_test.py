#!/usr/bin/env python3
"""Create and upload CI test resources for `task_spatial_perturbation` to LaminDB.

Generates `train.anndata.zarr`, `test.anndata.zarr`, `solution.anndata.zarr`,
`prediction.anndata.zarr`, and `score.json` for query
`whole_brain_atlas_test__astrocyte__Thalamus__Isocortex` from the LaminDB Common Dataset
artifact `JXXl6AKBD6hBfyaS0000`, and saves them as one LaminDB Collection under
`resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex`
in `openproblems-bio/openproblems-staging`.

Run from the root of the repository:
    uv run scripts/create_test_resources/whole_brain_atlas_test.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import lamindb as ln  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTANCE = (REPO_ROOT / ".lamin" / "current_instance").read_text().strip()
if ln.setup.settings.instance.slug != INSTANCE:
    ln.connect(INSTANCE)

sys.path.insert(0, str(REPO_ROOT / "common" / "helper_functions"))
import lamin_helpers as helpers  # noqa: E402

QUERY_ID = "astrocyte__Thalamus__Isocortex"
QUERY_DATASET_ID = f"whole_brain_atlas_test__{QUERY_ID}"


def run_script(rel_script: str, **kwargs: object) -> None:
    cmd = [sys.executable, str(REPO_ROOT / rel_script)]
    for key, val in kwargs.items():
        cmd += [f"--{key}", str(val)]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


helpers.track("scripts/create_test_resources/whole_brain_atlas_test.py")

dataset = ln.Artifact.get("JXXl6AKBD6hBfyaS0000").cache()
output_dir = Path(tempfile.mkdtemp()) / QUERY_DATASET_ID
output_dir.mkdir(parents=True, exist_ok=True)

run_script(
    "src/data_processors/process_dataset/script.py",
    input=dataset,
    query_id=QUERY_ID,
    output_train=output_dir / "train.anndata.zarr",
    output_test=output_dir / "test.anndata.zarr",
    output_solution=output_dir / "solution.anndata.zarr",
)

run_script(
    "src/methods/ct_mean_shift/script.py",
    input_train=output_dir / "train.anndata.zarr",
    input_test=output_dir / "test.anndata.zarr",
    output=output_dir / "prediction.anndata.zarr",
)

run_script(
    "src/metrics/energy_distance/script.py",
    input_prediction=output_dir / "prediction.anndata.zarr",
    input_solution=output_dir / "solution.anndata.zarr",
    output=output_dir / "score.json",
)

collection = helpers.save_collection(
    output_dir,
    [
        "train.anndata.zarr",
        "test.anndata.zarr",
        "solution.anndata.zarr",
        "prediction.anndata.zarr",
        "score.json",
    ],
    key=f"resources_test/{helpers.TASK}/{QUERY_DATASET_ID}",
    description=(
        "Mouse whole-brain MERFISH test subset (astrocyte: Thalamus -> Isocortex), "
        "processed into train, test, and solution Zarrs with ct_mean_shift prediction and energy_distance score"
    ),
)
print(f"COLLECTION_UID={collection.uid}")
ln.finish()
