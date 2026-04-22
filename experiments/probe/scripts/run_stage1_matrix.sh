#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-image}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/bagel_new/bin/python}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
CONFIG_ROOT="experiments/probe/configs/stage1"

run_one() {
  local config_path="$1"
  local mode="$2"
  local run_tag
  run_tag="$(basename "${config_path%.yaml}")"

  echo "[stage1] extraction config=${config_path} mode=${mode} run_tag=${run_tag}"
  "${PYTHON_BIN}" experiments/probe/scripts/launch_extract_states.py \
    --config "${config_path}" \
    --mode "${mode}" \
    --split test \
    --gpus "${GPUS}" \
    --run-tag "${run_tag}"

  echo "[stage1] existence config=${config_path} run_tag=${run_tag}"
  "${PYTHON_BIN}" experiments/probe/scripts/run_existence.py \
    --config "${config_path}" \
    --split test \
    --run-tag "${run_tag}"
}

run_variant() {
  local variant="$1"
  run_one "${CONFIG_ROOT}/stage1_v_static_${variant}.yaml" "static"
  run_one "${CONFIG_ROOT}/stage1_a_static_${variant}.yaml" "static"
  run_one "${CONFIG_ROOT}/stage1_va_joint_${variant}.yaml" "static"
  run_one "${CONFIG_ROOT}/stage1_v_to_a_incremental_${variant}.yaml" "incremental"
  run_one "${CONFIG_ROOT}/stage1_a_to_v_incremental_${variant}.yaml" "incremental"
}

case "${VARIANT}" in
  image)
    run_variant "image"
    ;;
  object_only)
    run_variant "object_only"
    ;;
  both)
    run_variant "image"
    run_variant "object_only"
    ;;
  *)
    echo "Usage: bash experiments/probe/scripts/run_stage1_matrix.sh [image|object_only|both]" >&2
    exit 1
    ;;
esac
