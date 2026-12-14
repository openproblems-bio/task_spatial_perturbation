#!/usr/bin/env python3
"""Fetch `whole_brain_atlas_test.anndata.zarr` from LaminDB (`openproblems-bio/openproblems-staging`)."""

import os
from pathlib import Path
import shutil

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import lamindb as ln  # noqa: E402

UID = "JXXl6AKBD6hBfyaS0000"
REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "resources_test" / "common" / "whole_brain_atlas_test" / "dataset.anndata.zarr"


def main() -> None:
    ln.connect("openproblems-bio/openproblems-staging")
    artifact = ln.Artifact.get(UID)
    print(f"Fetching {artifact.key} (uid={artifact.uid}) ...", flush=True)
    cached = artifact.cache(is_run_input=False)
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cached, DEST)
    print(f"Saved to {DEST}", flush=True)


if __name__ == "__main__":
    main()
