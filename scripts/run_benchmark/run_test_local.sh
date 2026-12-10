#!/bin/bash

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

set -e

# TODO: remove once viash generates configs the strict parser accepts, see viash-io/viash#806
export NXF_SYNTAX_PARSER="${NXF_SYNTAX_PARSER:-v1}"

# OpenProblems base images are published for linux/amd64; OrbStack on Apple Silicon
# translates them transparently when DOCKER_DEFAULT_PLATFORM=linux/amd64 is set.
if [ "$(uname -m)" = "arm64" ]; then
  export DOCKER_DEFAULT_PLATFORM=linux/amd64
fi

echo "Running Spatial Context Transfer benchmark on test data"
echo "  Make sure to run 'scripts/project/build_all_docker_containers.sh' first!"

TEST_QUERY_DIR="resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex"
RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)"
publish_dir="temp/results/${RUN_ID}"

CONFIG_FILE="common/nextflow_helpers/labels_ci.config"
EXTRA_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1 && [ "$(uname -s)" = "Linux" ]; then
  CONFIG_FILE="scripts/run_benchmark/docker_gpu.config"
else
  EXTRA_ARGS+=(--methods_exclude "cellina;steamboat;spatialprop;discell;tabicl_expression;tabicl_composition")
fi

nextflow run . \
  -main-script target/nextflow/workflows/run_benchmark/main.nf \
  -profile docker \
  -resume \
  -with-trace "$publish_dir/trace.txt" \
  -c "$CONFIG_FILE" \
  --id whole_brain_atlas_test__astrocyte__Thalamus__Isocortex \
  --input_train "${TEST_QUERY_DIR}/train.anndata.zarr" \
  --input_test "${TEST_QUERY_DIR}/test.anndata.zarr" \
  --input_solution "${TEST_QUERY_DIR}/solution.anndata.zarr" \
  --output_state state.yaml \
  --publish_dir "$publish_dir" \
  "${EXTRA_ARGS[@]}" \
  "$@"
