#!/usr/bin/env bash
# End-to-end 3-stage overnight OpenProblems workstation verification (rootless Podman + NVIDIA CDI).
# Runs Nextflow work dirs and Podman containers on fast node-local scratch ($TMPDIR / /tmp) while
# archiving logs, published results, HTML QC reports, and MORNING_SUMMARY.md to $SCOPE_OUTPUTS (or temp/results).

set -uo pipefail

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

export PATH="$HOME/.pixi/bin:$HOME/.local/bin:/run/wrappers/bin:/run/current-system/sw/bin:$PATH"
if [ -n "${NIX_NVIDIA_DRIVER_LIB_DIR:-}" ] && [ -d "$NIX_NVIDIA_DRIVER_LIB_DIR" ]; then
  export LD_LIBRARY_PATH="${NIX_NVIDIA_DRIVER_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export ANNDATA_AUTO_SHARD_ZARR_V3=1
export NXF_SYNTAX_PARSER=v1
export OP_GPU_DEVICE="${OP_GPU_DEVICE:-1}"

if ! id -nG 2>/dev/null | grep -qw docker; then
  systemctl --user start podman.socket 2>/dev/null || true
  if [ -S "/run/user/$(id -u)/podman/podman.sock" ]; then
    export DOCKER_HOST="unix:///run/user/$(id -u)/podman/podman.sock"
    export DOCKER_BUILDKIT=0
  fi
fi

RUN_TAG="${RUN_TAG:-$(date +%Y-%m-%d_%H-%M-%S)}"
TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
LOCAL_ROOT="${LOCAL_ROOT:-${TMP_BASE}/${USER:-user}-op-overnight/${RUN_TAG}}"
ARCHIVE_BASE="${SCOPE_OUTPUTS:-$REPO_ROOT/temp/results}"
SDS_OUT="${SDS_OUT:-${ARCHIVE_OUT:-${ARCHIVE_BASE}/openproblems_overnight_${RUN_TAG}}}"

mkdir -p "$LOCAL_ROOT"/{common,datasets,published,work,logs,lamin_cache} "$SDS_OUT"
export NXF_WORK="$LOCAL_ROOT/work"
export NXF_TEMP="$LOCAL_ROOT"

MAIN_LOG="$LOCAL_ROOT/logs/overnight.log"
STATUS_TSV="$SDS_OUT/stage_status.tsv"
: > "$STATUS_TSV"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$MAIN_LOG" "$SDS_OUT/overnight.log"
}

sync_summary() {
  cp -f "$MAIN_LOG" "$SDS_OUT/overnight.log" 2>/dev/null || true
  uv run --project "$LOCAL_REPO" python "$LOCAL_REPO/scripts/summarize_overnight.py" --out-root "$SDS_OUT" 2>/dev/null || true
}

record_stage() {
  local name="$1" status="$2" secs="$3"
  printf "%s\t%s\t%s\n" "$name" "$status" "$secs" >> "$STATUS_TSV"
  sync_summary
}

# Copy tracked codebase onto local NVMe so rootless Podman never has to bind-mount SSHFS
LOCAL_REPO="$LOCAL_ROOT/repo"
mkdir -p "$LOCAL_REPO"
tar -C "$REPO_ROOT" --exclude='.git' --exclude='target' --exclude='work' --exclude='temp' --exclude='resources*' --exclude='.venv' -cf - . | tar -C "$LOCAL_REPO" -xf -
cp -r "$REPO_ROOT/.git" "$LOCAL_REPO/.git"
cd "$LOCAL_REPO"

# Materialize .venv on fast node-local NVMe so uv/lamindb cold imports take <1s instead of ~60s over SSHFS
export UV_PROJECT_ENVIRONMENT="$LOCAL_ROOT/.venv"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMP_BASE}/${USER:-user}-uv-cache}"
uv sync --frozen --project "$LOCAL_REPO" >/dev/null 2>&1

GIT_COMMIT=$(git rev-parse HEAD)
HOST_NAME=$(hostname)

cat > "$SDS_OUT/run_manifest.json" <<EOF
{
  "run_tag": "${RUN_TAG}",
  "host": "${HOST_NAME}",
  "git_commit": "${GIT_COMMIT}",
  "gpu_device": "${OP_GPU_DEVICE}",
  "local_root": "${LOCAL_ROOT}",
  "sds_output_dir": "${SDS_OUT}",
  "started_at": "$(date -Iseconds)"
}
EOF

log "=== Stage 0: Preflight on ${HOST_NAME} (commit ${GIT_COMMIT}, GPU ${OP_GPU_DEVICE}) ==="
log "Java: $(java -version 2>&1 | head -n 1)"
log "Viash: $(viash --version)"
log "Nextflow: $(nextflow -version | tr '\n' ' ')"
log "Podman GPU CDI check:"
podman run --rm --device "nvidia.com/gpu=${OP_GPU_DEVICE}" ubuntu:24.04 nvidia-smi -L 2>&1 | tee -a "$MAIN_LOG" "$SDS_OUT/overnight.log"

fetch_lamin_dataset() {
  local uid="$1" dest="$2"
  LAMIN_UID="$uid" DEST_PATH="$dest" uv run --project "$LOCAL_REPO" python - <<'PY'
import json, os, shutil
from pathlib import Path
import anndata as ad
import lamindb as ln

uid = os.environ["LAMIN_UID"]
dest = Path(os.environ["DEST_PATH"])
if dest.exists():
    shutil.rmtree(dest)
dest.parent.mkdir(parents=True, exist_ok=True)
ln.connect("openproblems-bio/openproblems-staging")
art = ln.Artifact.get(uid)
cached = Path(art.cache())
shutil.copytree(cached, dest)
adata = ad.read_zarr(dest)
queries = json.loads(str(adata.uns["queries_json"]))
print(f"Fetched {uid} -> {dest} shape={adata.shape} n_queries={len(queries)} first_query={queries[0]['query_id']}")
PY
}

first_query_id() {
  local zarr_path="$1"
  ZARR_PATH="$zarr_path" uv run --project "$LOCAL_REPO" python - <<'PY'
import json, os
import anndata as ad
adata = ad.read_zarr(os.environ["ZARR_PATH"])
queries = json.loads(str(adata.uns["queries_json"]))
print(queries[0]["query_id"])
PY
}

# ==============================================================================
# STAGE 1: Build all containers (incl. GPU), run `viash ns test`, and E2E test dataset
# ==============================================================================
T0=$(date +%s)
log "=== Stage 1A: Building all 34 Viash configs + 16 container images (incl. GPU models) ==="
if viash ns build --parallel --setup cachedbuild > "$LOCAL_ROOT/logs/stage1_build.log" 2>&1; then
  cp -f "$LOCAL_ROOT/logs/stage1_build.log" "$SDS_OUT/stage1_build.log"
  log "Stage 1A SUCCEEDED (all 34 configs & container images built)."
  record_stage "stage1a_viash_build" "SUCCEEDED" "$(( $(date +%s) - T0 ))"
else
  cp -f "$LOCAL_ROOT/logs/stage1_build.log" "$SDS_OUT/stage1_build.log"
  log "Stage 1A FAILED — see stage1_build.log."
  record_stage "stage1a_viash_build" "FAILED" "$(( $(date +%s) - T0 ))"
  exit 1
fi

T0=$(date +%s)
log "=== Stage 1B: Fetch test resources & run full viash ns test (all 16 components) ==="
fetch_lamin_dataset "JXXl6AKBD6hBfyaS0000" "$LOCAL_REPO/resources_test/common/whole_brain_atlas_test/dataset.anndata.zarr" | tee -a "$MAIN_LOG" "$SDS_OUT/overnight.log"
mkdir -p "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex"
"$LOCAL_REPO/target/executable/data_processors/process_dataset/process_dataset" \
  --input "$LOCAL_REPO/resources_test/common/whole_brain_atlas_test/dataset.anndata.zarr" \
  --query_id "astrocyte__Thalamus__Isocortex" \
  --output_train "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr" \
  --output_test "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr" \
  --output_solution "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/solution.anndata.zarr"
"$LOCAL_REPO/target/executable/control_methods/technical_duplicate/technical_duplicate" \
  --input_train "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr" \
  --input_test "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr" \
  --input_solution "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/solution.anndata.zarr" \
  --output "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/prediction.anndata.zarr"
"$LOCAL_REPO/target/executable/metrics/energy_distance/energy_distance" \
  --input_solution "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/solution.anndata.zarr" \
  --input_prediction "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/prediction.anndata.zarr" \
  --output "$LOCAL_REPO/resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/score.json"

if viash ns test --parallel > "$LOCAL_ROOT/logs/stage1_viash_ns_test.log" 2>&1; then
  cp -f "$LOCAL_ROOT/logs/stage1_viash_ns_test.log" "$SDS_OUT/stage1_viash_ns_test.log"
  log "Stage 1B SUCCEEDED (viash ns test passed across all components)."
  record_stage "stage1b_viash_ns_test" "SUCCEEDED" "$(( $(date +%s) - T0 ))"
else
  cp -f "$LOCAL_ROOT/logs/stage1_viash_ns_test.log" "$SDS_OUT/stage1_viash_ns_test.log"
  log "Stage 1B had test failures — see stage1_viash_ns_test.log; continuing to Nextflow Podman+GPU stages."
  record_stage "stage1b_viash_ns_test" "WARN" "$(( $(date +%s) - T0 ))"
fi

run_study_pipeline() {
  local stage_name="$1"
  local study_id="$2"
  local lamin_uid="$3"
  local queries_filter="$4"

  local t_start=$(date +%s)
  log "=== Running ${stage_name} (${study_id}, Lamin ${lamin_uid}, filter='${queries_filter:-ALL}') ==="

  local common_zarr="$LOCAL_ROOT/common/${study_id}/dataset.anndata.zarr"
  fetch_lamin_dataset "$lamin_uid" "$common_zarr" | tee -a "$MAIN_LOG" "$SDS_OUT/overnight.log"

  if [ "$queries_filter" = "FIRST" ]; then
    queries_filter=$(first_query_id "$common_zarr" | tail -n 1)
    log "Selected representative query for ${study_id}: ${queries_filter}"
  fi

  local proc_dir="$LOCAL_ROOT/datasets/${stage_name}"
  local pub_dir="$LOCAL_ROOT/published/${stage_name}"
  local proc_params="$LOCAL_ROOT/${stage_name}_proc_params.yaml"
  local bench_params="$LOCAL_ROOT/${stage_name}_bench_params.yaml"

  if [ -n "$queries_filter" ]; then
    cat > "$proc_params" <<EOF
param_list:
  - id: ${study_id}
    input: ${common_zarr}
    queries_include:
      - ${queries_filter}
output_state: '\$id/state.yaml'
settings: '{"output_train": "\$id/train.anndata.zarr", "output_test": "\$id/test.anndata.zarr", "output_solution": "\$id/solution.anndata.zarr"}'
publish_dir: ${proc_dir}
EOF
  else
    cat > "$proc_params" <<EOF
param_list:
  - id: ${study_id}
    input: ${common_zarr}
output_state: '\$id/state.yaml'
settings: '{"output_train": "\$id/train.anndata.zarr", "output_test": "\$id/test.anndata.zarr", "output_solution": "\$id/solution.anndata.zarr"}'
publish_dir: ${proc_dir}
EOF
  fi

  log "[${stage_name}] Running process_datasets..."
  if ! nextflow run . \
    -main-script target/nextflow/workflows/process_datasets/main.nf \
    -profile podman \
    -c scripts/run_benchmark/workstation_podman_gpu.config \
    -params-file "$proc_params" \
    > "$LOCAL_ROOT/logs/${stage_name}_process_datasets.log" 2>&1; then
    cp -f "$LOCAL_ROOT/logs/${stage_name}_process_datasets.log" "$SDS_OUT/${stage_name}_process_datasets.log"
    log "[${stage_name}] process_datasets FAILED."
    record_stage "$stage_name" "FAILED_PROCESS_DATASETS" "$(( $(date +%s) - t_start ))"
    return 1
  fi
  cp -f "$LOCAL_ROOT/logs/${stage_name}_process_datasets.log" "$SDS_OUT/${stage_name}_process_datasets.log"

  cat > "$bench_params" <<EOF
input_states: ${proc_dir}/**/state.yaml
rename_keys: 'input_train:output_train;input_test:output_test;input_solution:output_solution'
output_state: "state.yaml"
publish_dir: "${pub_dir}"
EOF

  log "[${stage_name}] Running run_benchmark (all 12 methods incl. GPU ${OP_GPU_DEVICE} x 3 metrics)..."
  if nextflow run . \
    -main-script target/nextflow/workflows/run_benchmark/main.nf \
    -profile podman \
    -entry auto \
    -with-trace "${pub_dir}/trace.txt" \
    -c scripts/run_benchmark/workstation_podman_gpu.config \
    -params-file "$bench_params" \
    > "$LOCAL_ROOT/logs/${stage_name}_run_benchmark.log" 2>&1; then
    cp -f "$LOCAL_ROOT/logs/${stage_name}_run_benchmark.log" "$SDS_OUT/${stage_name}_run_benchmark.log"
    mkdir -p "$SDS_OUT/${stage_name}"
    cp -rf "${pub_dir}/"* "$SDS_OUT/${stage_name}/" 2>/dev/null || true
    log "[${stage_name}] SUCCEEDED in $(( $(date +%s) - t_start ))s."
    record_stage "$stage_name" "SUCCEEDED" "$(( $(date +%s) - t_start ))"
    # Free intermediate processed Zarrs & work dir before next large study
    rm -rf "$proc_dir" "$common_zarr" "$LOCAL_ROOT/work/"*
    return 0
  else
    cp -f "$LOCAL_ROOT/logs/${stage_name}_run_benchmark.log" "$SDS_OUT/${stage_name}_run_benchmark.log"
    mkdir -p "$SDS_OUT/${stage_name}"
    cp -rf "${pub_dir}/"* "$SDS_OUT/${stage_name}/" 2>/dev/null || true
    log "[${stage_name}] FAILED in $(( $(date +%s) - t_start ))s — see ${stage_name}_run_benchmark.log."
    record_stage "$stage_name" "FAILED_RUN_BENCHMARK" "$(( $(date +%s) - t_start ))"
    rm -rf "$proc_dir" "$common_zarr"
    return 1
  fi
}

# Stage 1C: End-to-end Podman + GPU benchmark on whole_brain_atlas_test (both test queries)
run_study_pipeline "stage1c_brain_test" "whole_brain_atlas_test" "JXXl6AKBD6hBfyaS0000" ""

# Stage 2: Full real whole_brain_atlas benchmark (all 10 unflagged queries x 12 methods x 3 metrics)
run_study_pipeline "stage2_whole_brain_atlas" "whole_brain_atlas" "wbmorNzHvsq3yUDQ0000" ""

# Stage 3A: Representative query on ovarian_cancer_xenium (363k x 5,101)
run_study_pipeline "stage3a_ovarian_cancer_xenium" "ovarian_cancer_xenium" "KRRiK6AmEOORuJVW0000" "FIRST"

# Stage 3B: Representative query on colorectal_cancer_atlas (2.44M x 2,000)
run_study_pipeline "stage3b_colorectal_cancer_atlas" "colorectal_cancer_atlas" "4KawUGShluIXdEDl0000" "FIRST"

# Stage 3C: Representative query on spac_seq CRISPR bystander PoC (530k x 2,000)
run_study_pipeline "stage3c_spac_seq" "spac_seq" "OMolcBz70V1z2Yly0002" "FIRST"

log "=== ALL OVERNIGHT STAGES FINISHED ==="
sync_summary
log "Summary written to: ${SDS_OUT}/MORNING_SUMMARY.md"
