#!/usr/bin/env bash
set -euo pipefail

# Multi-layout CEC cross-play evaluation launcher.
# Output structure:
#   <OUTPUT_ROOT>/<layout>/csv/*.csv
#   <OUTPUT_ROOT>/<layout>/cross/*.gif   (when RUN_VIZ=True)

if [[ -n "${PYTHONPATH:-}" ]]; then
  echo "[INFO] Clearing inherited PYTHONPATH for CEC evaluation."
fi
unset PYTHONPATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

is_true() {
  case "${1:-}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON) return 0 ;;
    *) return 1 ;;
  esac
}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

ENV_NAME="${ENV_NAME:-overcooked}"
RANDOM_RESET_FN="${RANDOM_RESET_FN:-reset_all}"
EVAL_ON_IK="${EVAL_ON_IK:-True}"            # ENV_KWARGS.random_reset (eval environment mode)
MODEL_IK="${MODEL_IK:-False}"               # TEST_KWARGS.ik (which checkpoint path to load)
CKPT_ID="${CKPT_ID:-2}"
NUM_MODEL_SEEDS="${NUM_MODEL_SEEDS:-5}"
NUM_TRAJS_CSV="${NUM_TRAJS_CSV:-100}"
RUN_VIZ="${RUN_VIZ:-False}"
NUM_TRAJS_VIZ="${NUM_TRAJS_VIZ:-2}"
NUM_STEPS_EVAL="${NUM_STEPS_EVAL:-400}"
GRAPH_NET="${GRAPH_NET:-False}"
CKPT_FORMAT="${CKPT_FORMAT:-orbax}"
WANDB_MODE="${WANDB_MODE:-disabled}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/cross_eval_outputs}"
SANITIZE_JAX_ENV="${SANITIZE_JAX_ENV:-True}"  # unset LD_LIBRARY_PATH/XLA_FLAGS before python

declare -a LAYOUTS=(
  "cramped_room_9"
  "counter_circuit_9"
  "forced_coord_9"
  "asymm_advantages_9"
  "coord_ring_9"
)

usage() {
  cat <<'EOF'
Usage:
  ./baselines/CEC/run_cross_eval_factory.sh [options]

Options:
  --gpu <id>                CUDA_VISIBLE_DEVICES (default: 0)
  --layout <name>           Add one layout (repeatable)
  --layouts <a,b,c>         Add multiple layouts (comma-separated)
  --ckpt-id <id>            Checkpoint id to evaluate (default: 2)
  --model-ik <True|False>   TEST_KWARGS.ik (checkpoint source mode)
  --eval-on-ik <True|False> ENV_KWARGS.random_reset (eval env mode)
  --num-model-seeds <n>     Number of model seeds loaded (default: 5)
  --num-steps <n>           Episode/eval rollout length; also sets ENV_KWARGS.max_steps (default: 400)
  --num-trajs-csv <n>       Trajectories per pair for csv eval (default: 100)
  --run-viz                 Also generate gifs under layout/cross
  --num-trajs-viz <n>       Trajectories per pair for viz mode (default: 2)
  --output-root <path>      Root output dir (default: <repo>/cross_eval_outputs)
  --random-reset-fn <name>  reset_all or reset_counter_circuit (default: reset_all)
  --graph-net <True|False>  GRAPH_NET override (default: False)
  --help                    Show this help
EOF
}

custom_layouts=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      CUDA_VISIBLE_DEVICES="$2"
      export CUDA_VISIBLE_DEVICES
      shift 2
      ;;
    --layout)
      if ! $custom_layouts; then
        LAYOUTS=()
        custom_layouts=true
      fi
      LAYOUTS+=("$2")
      shift 2
      ;;
    --layouts)
      if ! $custom_layouts; then
        LAYOUTS=()
        custom_layouts=true
      fi
      IFS=',' read -r -a parsed_layouts <<< "$2"
      for layout in "${parsed_layouts[@]}"; do
        [[ -n "${layout}" ]] && LAYOUTS+=("${layout}")
      done
      shift 2
      ;;
    --ckpt-id)
      CKPT_ID="$2"
      shift 2
      ;;
    --model-ik)
      MODEL_IK="$2"
      shift 2
      ;;
    --eval-on-ik)
      EVAL_ON_IK="$2"
      shift 2
      ;;
    --num-model-seeds)
      NUM_MODEL_SEEDS="$2"
      shift 2
      ;;
    --num-steps)
      NUM_STEPS_EVAL="$2"
      shift 2
      ;;
    --num-trajs-csv)
      NUM_TRAJS_CSV="$2"
      shift 2
      ;;
    --run-viz)
      RUN_VIZ="True"
      shift
      ;;
    --num-trajs-viz)
      NUM_TRAJS_VIZ="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --random-reset-fn)
      RANDOM_RESET_FN="$2"
      shift 2
      ;;
    --graph-net)
      GRAPH_NET="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ ${#LAYOUTS[@]} -eq 0 ]]; then
  echo "[ERROR] No layouts specified."
  exit 1
fi

echo "=============================================="
echo "CEC Cross-Play Evaluation Factory"
echo "REPO_ROOT=${REPO_ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "LAYOUTS=${LAYOUTS[*]}"
echo "CKPT_ID=${CKPT_ID}"
echo "MODEL_IK=${MODEL_IK}"
echo "EVAL_ON_IK=${EVAL_ON_IK}"
echo "NUM_MODEL_SEEDS=${NUM_MODEL_SEEDS}"
echo "NUM_STEPS_EVAL=${NUM_STEPS_EVAL}"
echo "ENV_KWARGS.max_steps=${NUM_STEPS_EVAL}"
echo "NUM_TRAJS_CSV=${NUM_TRAJS_CSV}"
echo "RUN_VIZ=${RUN_VIZ} (NUM_TRAJS_VIZ=${NUM_TRAJS_VIZ})"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "RANDOM_RESET_FN=${RANDOM_RESET_FN}"
echo "GRAPH_NET=${GRAPH_NET}"
echo "=============================================="

run_eval() {
  local layout="$1"
  local plot_mode="$2"
  local num_trajs="$3"

  local cmd=(
    python baselines/CEC/test_general.py
    ENV_NAME="${ENV_NAME}"
    ENV_KWARGS.layout="${layout}"
    ENV_KWARGS.random_reset="${EVAL_ON_IK}"
    ENV_KWARGS.random_reset_fn="${RANDOM_RESET_FN}"
    ENV_KWARGS.max_steps="${NUM_STEPS_EVAL}"
    TEST_KWARGS.ik="${MODEL_IK}"
    TRAIN_KWARGS.ckpt_id="${CKPT_ID}"
    TRAIN_KWARGS.ckpt_format="${CKPT_FORMAT}"
    NUM_STEPS="${NUM_STEPS_EVAL}"
    TEST_KWARGS.num_model_seeds="${NUM_MODEL_SEEDS}"
    TEST_KWARGS.num_trajs="${num_trajs}"
    TEST_KWARGS.plot="${plot_mode}"
    TEST_KWARGS.export_root="${OUTPUT_ROOT}"
    GRAPH_NET="${GRAPH_NET}"
    WANDB_MODE="${WANDB_MODE}"
  )

  if is_true "${SANITIZE_JAX_ENV}"; then
    env -u LD_LIBRARY_PATH -u XLA_FLAGS "${cmd[@]}"
  else
    "${cmd[@]}"
  fi
}

for layout in "${LAYOUTS[@]}"; do
  echo ""
  echo "========== [Layout: ${layout}] CSV Evaluation =========="
  mkdir -p "${OUTPUT_ROOT}/${layout}/csv" "${OUTPUT_ROOT}/${layout}/cross"
  run_eval "${layout}" "False" "${NUM_TRAJS_CSV}"

  if is_true "${RUN_VIZ}"; then
    echo "========== [Layout: ${layout}] Visualization =========="
    run_eval "${layout}" "True" "${NUM_TRAJS_VIZ}"
  fi
done

echo ""
echo "[DONE] Outputs saved under: ${OUTPUT_ROOT}"



# ./run_cross_eval_factory.sh \
#   --gpu 0 \
#   --layouts cramped_room_9,counter_circuit_9,forced_coord_9,asymm_advantages_9,coord_ring_9 \
#   --ckpt-id 2 \
#   --model-ik False \
#   --num-model-seeds 5 \
#   --num-trajs-csv 100 \
#   --run-viz \
#   --num-trajs-viz 2 \
#   --output-root /home/mlic/mingukang/cec-zero-shot/cross_eval_outputs

# ./run_cross_eval_factory.sh \
#    --gpu 0 \
#    --layouts cramped_room_9,counter_circuit_9,forced_coord_9,asymm_advantages_9,coord_ring_9 \
#    --ckpt-id 2 \
#    --model-ik False \
#    --num-model-seeds 5 \
#    --num-trajs-csv 5 \
#    --run-viz \
#    --num-trajs-viz 1 \
#    --output-root /home/mlic/mingukang/cec-zero-shot/cross_eval_outputs
