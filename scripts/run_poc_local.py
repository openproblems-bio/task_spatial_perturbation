#!/usr/bin/env python3
"""Run `process_dataset`, controls, CPU baselines, and metrics natively without Docker.

Also generates `resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/`
so Viash component tests (`viash ns test`) have valid `train`, `test`, `solution`, and `prediction` Zarr stores.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COMMON_ZARR = REPO / "resources_test" / "common" / "whole_brain_atlas_test" / "dataset.anndata.zarr"
QUERY_ID = "astrocyte__Thalamus__Isocortex"
TASK_TEST_DIR = REPO / "resources_test" / "task_spatial_perturbation" / f"whole_brain_atlas_test__{QUERY_ID}"
OUT_DIR = REPO / "temp" / "poc_smoke"

CONTROLS = ("technical_duplicate", "no_change")
CPU_METHODS = ("mean_shift", "ct_mean_shift", "ridge_expression", "ridge_composition")
METRICS = ("energy_distance", "rmse", "pearson_delta")


def run_step(script: Path, args: list[str]) -> None:
    cmd = [sys.executable, str(script), *args]
    subprocess.run(cmd, check=True, cwd=REPO)


def main() -> None:
    if not COMMON_ZARR.exists():
        raise FileNotFoundError(
            f"Missing {COMMON_ZARR}; sync from LaminDB (`JXXl6AKBD6hBfyaS0000`) first."
        )
    if TASK_TEST_DIR.exists():
        shutil.rmtree(TASK_TEST_DIR)
    TASK_TEST_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_p = TASK_TEST_DIR / "train.anndata.zarr"
    test_p = TASK_TEST_DIR / "test.anndata.zarr"
    sol_p = TASK_TEST_DIR / "solution.anndata.zarr"

    print("== 1. Running process_dataset ==", flush=True)
    run_step(
        REPO / "src" / "data_processors" / "process_dataset" / "script.py",
        [
            "--input", str(COMMON_ZARR),
            "--query_id", QUERY_ID,
            "--output_train", str(train_p),
            "--output_test", str(test_p),
            "--output_solution", str(sol_p),
        ],
    )

    rows = []
    all_runners = [
        *((c, REPO / "src" / "control_methods" / c / "script.py", True) for c in CONTROLS),
        *((m, REPO / "src" / "methods" / m / "script.py", False) for m in CPU_METHODS),
    ]
    for name, script, is_ctrl in all_runners:
        print(f"== 2. Running {'control' if is_ctrl else 'method'}: {name} ==", flush=True)
        pred_p = OUT_DIR / f"{name}.prediction.anndata.zarr"
        args = ["--input_train", str(train_p), "--input_test", str(test_p), "--output", str(pred_p)]
        if is_ctrl:
            args.extend(["--input_solution", str(sol_p)])
        run_step(script, args)
        if name == "ridge_expression":
            shutil.copytree(pred_p, TASK_TEST_DIR / "prediction.anndata.zarr")

        for metric in METRICS:
            score_p = OUT_DIR / f"{name}.{metric}.score.json"
            run_step(
                REPO / "src" / "metrics" / metric / "script.py",
                ["--input_solution", str(sol_p), "--input_prediction", str(pred_p), "--output", str(score_p)],
            )
            payload = json.loads(score_p.read_text())
            if name == "ridge_expression" and metric == "energy_distance":
                shutil.copy2(score_p, TASK_TEST_DIR / "score.json")
            for mid, mval in zip(payload["metric_ids"], payload["metric_values"]):
                rows.append({"method_id": name, "metric_id": mid, "value": mval})

    df = pd.DataFrame(rows).pivot(index="method_id", columns="metric_id", values="value")
    df = df.loc[[r[0] for r in all_runners], list(METRICS)]
    print("\n=== Smoke Benchmark Score Table (whole_brain_atlas_test) ===")
    print(df.to_string(float_format=lambda v: f"{v:.5f}"))

    # Sanity check: technical_duplicate beats no_change on every metric
    assert df.loc["technical_duplicate", "energy_distance"] < df.loc["no_change", "energy_distance"]
    assert df.loc["technical_duplicate", "rmse"] < df.loc["no_change", "rmse"]
    assert df.loc["technical_duplicate", "pearson_delta"] > df.loc["no_change", "pearson_delta"]
    print("\nAll observational control bracketing checks passed!", flush=True)

    run_crispr_neighborhood_smoke()


def run_crispr_neighborhood_smoke() -> None:
    """Verify SPAC-seq CRISPR-neighborhood overrides (`ambiguous`, 4-domain collapse, 75 um micro-tiles, section gate)."""
    print("\n== 3. Running CRISPR-neighborhood protocol smoke check ==", flush=True)
    crispr_dir = OUT_DIR / "crispr_smoke"
    crispr_dir.mkdir(parents=True, exist_ok=True)

    base = ad.read_zarr(COMMON_ZARR)
    obs = base.obs.copy()
    xy = np.asarray(base.obsm["spatial"], dtype=np.float64).copy()

    # Map Thalamus -> Control, Isocortex -> Icam1, and carve out synthetic `ambiguous`, `background`,
    # `other_perturbed` (`Bcam`), plus a tiny unevaluable second section (`sec_tiny`) to verify all gates.
    ctx = obs["context"].astype(str).to_numpy()
    ct = obs["cell_type"].astype(str).to_numpy()
    sec = obs["section_id"].astype(str).to_numpy()

    new_ctx = np.where(ctx == "Thalamus", "Control", np.where(ctx == "Isocortex", "Icam1", "background"))
    ctrl_astro = np.flatnonzero((ct == "astrocyte") & (new_ctx == "Control"))
    # Tag 15 cells as `ambiguous` (must be held out), 25 far cells as `background` (must remain in train),
    # and 30 non-focal cells as another perturbation `Bcam` (must collapse to `other_perturbed` in train).
    amb_rows = ctrl_astro[:15]
    bg_rows = ctrl_astro[15:40]
    new_ctx[amb_rows] = "ambiguous"
    new_ctx[bg_rows] = "background"
    # Push `background` rows >500 um away from `Icam1` so they sit strictly outside the 200 um buffer
    icam_xy = xy[new_ctx == "Icam1"]
    xy[bg_rows] = icam_xy.min(axis=0) - np.array([600.0, 600.0])

    non_astro_ctrl = np.flatnonzero((ct != "astrocyte") & (new_ctx == "Control"))[:40]
    new_ctx[non_astro_ctrl] = "Bcam"

    # Append 12 cells on `sec_tiny` (too small to pass 2 * min_cells_per_half = 100 -> must be gated out of test/sol)
    tiny_rows = np.concatenate([
        np.flatnonzero((ct == "astrocyte") & (new_ctx == "Control"))[:4],
        np.flatnonzero((ct == "astrocyte") & (new_ctx == "Icam1"))[:4],
        np.flatnonzero((ct != "astrocyte") & (new_ctx == "Icam1"))[:4],
    ])
    sec[tiny_rows] = "sec_tiny"

    obs["context"] = new_ctx
    obs["section_id"] = sec
    uns = dict(base.uns)
    uns["dataset_id"] = "spac_seq_smoke"
    uns["study_id"] = "spac_seq_smoke"
    uns["split_tile_um"] = 75.0
    uns["min_tiles_per_half"] = 2
    uns["min_cells_per_half"] = 50
    uns["min_reliability"] = 0.5
    uns["collapse_non_query_contexts"] = True
    uns["queries_json"] = json.dumps([
        {"query_id": "astrocyte__Control__Icam1", "cell_type": "astrocyte", "source": "Control", "target": "Icam1"}
    ])
    uns.pop("frozen_anchors", None)

    crispr_common = crispr_dir / "common.anndata.zarr"
    ad.AnnData(
        layers={"counts": base.layers["counts"], "normalized": base.layers["normalized"]},
        obs=obs,
        var=base.var.copy(),
        obsm={"spatial": xy},
        varm={"pca50_components": base.varm["pca50_components"]},
        uns=uns,
    ).write_zarr(crispr_common)

    tr_p = crispr_dir / "train.anndata.zarr"
    te_p = crispr_dir / "test.anndata.zarr"
    so_p = crispr_dir / "solution.anndata.zarr"
    run_step(
        REPO / "src" / "data_processors" / "process_dataset" / "script.py",
        [
            "--input", str(crispr_common),
            "--query_id", "astrocyte__Control__Icam1",
            "--output_train", str(tr_p),
            "--output_test", str(te_p),
            "--output_solution", str(so_p),
        ],
    )

    tr_ad = ad.read_zarr(tr_p)
    te_ad = ad.read_zarr(te_p)
    so_ad = ad.read_zarr(so_p)

    # 1) Ambiguous focal cells must be absent from train, while far background focal cells remain in train
    amb_ids = set(base.obs_names.astype(str)[amb_rows])
    bg_ids = set(base.obs_names.astype(str)[bg_rows])
    tr_ids = set(tr_ad.obs_names.astype(str))
    assert not (amb_ids & tr_ids), "Ambiguous focal cells leaked into train!"
    assert bg_ids.issubset(tr_ids), "Clean background focal cells were unexpectedly held out!"

    # 2) Train contexts must collapse to the 4 expected categories
    assert set(tr_ad.obs["context"].astype(str)).issubset({"Control", "Icam1", "other_perturbed", "unannotated"})
    assert "other_perturbed" in set(tr_ad.obs["context"].astype(str))

    # 3) Unevaluable `sec_tiny` must be excluded from test and solution
    assert "sec_tiny" not in set(te_ad.obs["section_id"].astype(str))
    assert "sec_tiny" not in set(so_ad.obs["section_id"].astype(str))
    assert float(so_ad.uns["min_reliability"]) == 0.5
    assert float(so_ad.uns["split_tile_um"]) == 75.0

    # 4) Run controls + ridge_expression + metrics end-to-end
    c_rows = []
    for name, script, is_ctrl in (
        ("technical_duplicate", REPO / "src" / "control_methods" / "technical_duplicate" / "script.py", True),
        ("no_change", REPO / "src" / "control_methods" / "no_change" / "script.py", True),
        ("ridge_expression", REPO / "src" / "methods" / "ridge_expression" / "script.py", False),
    ):
        pred_p = crispr_dir / f"{name}.prediction.anndata.zarr"
        args = ["--input_train", str(tr_p), "--input_test", str(te_p), "--output", str(pred_p)]
        if is_ctrl:
            args.extend(["--input_solution", str(so_p)])
        run_step(script, args)
        for metric in METRICS:
            sc_p = crispr_dir / f"{name}.{metric}.score.json"
            run_step(
                REPO / "src" / "metrics" / metric / "script.py",
                ["--input_solution", str(so_p), "--input_prediction", str(pred_p), "--output", str(sc_p)],
            )
            payload = json.loads(sc_p.read_text())
            for mid, mval in zip(payload["metric_ids"], payload["metric_values"]):
                assert mval is not None and np.isfinite(mval), f"Non-finite {mid} on {name}: {mval}"
                c_rows.append({"method_id": name, "metric_id": mid, "value": mval})

    cdf = pd.DataFrame(c_rows).pivot(index="method_id", columns="metric_id", values="value")
    print("\n=== CRISPR-Neighborhood Mode Smoke Table ===")
    print(cdf.to_string(float_format=lambda v: f"{v:.5f}"))
    assert cdf.loc["technical_duplicate", "energy_distance"] < cdf.loc["no_change", "energy_distance"]
    assert cdf.loc["technical_duplicate", "rmse"] < cdf.loc["no_change", "rmse"]
    assert cdf.loc["technical_duplicate", "pearson_delta"] > cdf.loc["no_change", "pearson_delta"]
    print("All CRISPR-neighborhood protocol assertions passed!", flush=True)


if __name__ == "__main__":
    main()
