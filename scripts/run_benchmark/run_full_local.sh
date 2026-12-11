#!/bin/bash

set -e

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

export NXF_SYNTAX_PARSER=v1

if [ "$(uname -m)" = "arm64" ]; then
  export DOCKER_DEFAULT_PLATFORM=linux/amd64
fi

CONFIG_FILE="common/nextflow_helpers/labels_ci.config"
if command -v nvidia-smi >/dev/null 2>&1 && [ "$(uname -s)" = "Linux" ]; then
  CONFIG_FILE="scripts/run_benchmark/docker_gpu.config"
fi

echo "Running full spatial context transfer benchmark locally (config: $CONFIG_FILE)"
echo "  Make sure to run 'viash ns build --parallel --setup cachedbuild' first!"

RUN_ID="${RUN_ID:-run_$(date +%Y-%m-%d_%H-%M-%S)}"
publish_dir="resources/results/${RUN_ID}"

cat > /tmp/params.yaml << HERE
input_states: resources/datasets/**/state.yaml
rename_keys: 'input_train:output_train;input_test:output_test;input_solution:output_solution'
output_state: "state.yaml"
publish_dir: "$publish_dir"
HERE

nextflow run . \
  -main-script target/nextflow/workflows/run_benchmark/main.nf \
  -profile docker \
  -resume \
  -entry auto \
  -with-trace "$publish_dir/trace.txt" \
  -c "$CONFIG_FILE" \
  -params-file /tmp/params.yaml \
  "$@"
