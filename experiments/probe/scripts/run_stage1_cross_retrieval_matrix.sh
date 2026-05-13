#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-image}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/bagel_new/bin/python}"
CONFIG_ROOT="experiments/probe/configs/stage1"

run_cross() {
  local variant="$1"
  local source="$2"
  local query_config="$3"
  local gallery_config="$4"
  local query_token="$5"
  local gallery_token="$6"
  local name="${source}_${query_token}_to_${gallery_token}"
  local run_tag="stage1_cross_${name}_${variant}"

  echo "[stage1-cross] name=${name} variant=${variant} run_tag=${run_tag}"
  "${PYTHON_BIN}" experiments/probe/scripts/run_cross_retrieval.py \
    --query-config "${query_config}" \
    --gallery-config "${gallery_config}" \
    --query-token-group "${query_token}" \
    --gallery-token-group "${gallery_token}" \
    --split test \
    --name "${name}" \
    --run-tag "${run_tag}"
}

run_variant() {
  local variant="$1"
  local v_static="${CONFIG_ROOT}/stage1_v_static_${variant}.yaml"
  local a_static="${CONFIG_ROOT}/stage1_a_static_${variant}.yaml"
  local va_joint="${CONFIG_ROOT}/stage1_va_joint_${variant}.yaml"

  run_cross "${variant}" "static" "${v_static}" "${a_static}" "vit" "vae"
  run_cross "${variant}" "static" "${a_static}" "${v_static}" "vae" "vit"
  run_cross "${variant}" "joint" "${va_joint}" "${va_joint}" "vit" "vae"
  run_cross "${variant}" "joint" "${va_joint}" "${va_joint}" "vae" "vit"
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
    echo "Usage: bash experiments/probe/scripts/run_stage1_cross_retrieval_matrix.sh [image|object_only|both]" >&2
    exit 1
    ;;
esac
