#!/usr/bin/env bash
set -euo pipefail

# Isolate CEC import path from other repos (e.g., ex-overcookedv2/JaxMARL).
if [[ -n "${PYTHONPATH:-}" ]]; then
  echo "[INFO] Clearing inherited PYTHONPATH for CEC launcher."
fi
unset PYTHONPATH

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# Run 5 seeds sequentially.
# For each seed, run 10M timesteps x 3 checkpoints (ckpt_id: 0,1,2) => total 30M.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Allow override, otherwise prefer ./.venv first, then ./venv.
if [[ -n "${PYTHON_BIN:-}" ]]; then
  if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[ERROR] PYTHON_BIN is set but not executable: ${PYTHON_BIN}"
    exit 1
  fi
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/venv/bin/python"
else
  echo "[ERROR] Python not found in ${REPO_ROOT}/venv or ${REPO_ROOT}/.venv"
  echo "        Create with uv: uv venv --python 3.10 venv && uv pip install --python venv/bin/python -e ."
  exit 1
fi
echo "PYTHON_BIN=${PYTHON_BIN}"

# -----------------------------
# Defaults (override via env)
# -----------------------------
ENV_NAME="${ENV_NAME:-overcooked}"
LAYOUT="${LAYOUT:-cramped_room_9}"
RANDOM_RESET="${RANDOM_RESET:-True}"          # True => CEC/IK mode, False => single-task
RANDOM_RESET_FN="${RANDOM_RESET_FN:-reset_all}"
GRAPH_NET="${GRAPH_NET:-False}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-cec-zsc-experiment}"
WANDB_ENTITY="${WANDB_ENTITY:-m-personal-experiment}"
if [[ -n "${WANDB_KEY_FILE:-}" ]]; then
  WANDB_KEY_FILE="${WANDB_KEY_FILE}"
elif [[ -f "${SCRIPT_DIR}/wandb_info/wandb_api_key" ]]; then
  WANDB_KEY_FILE="${SCRIPT_DIR}/wandb_info/wandb_api_key"
else
  WANDB_KEY_FILE="${REPO_ROOT}/wandb_info/wandb_api_key"
fi
OVERWRITE_CKPT="${OVERWRITE_CKPT:-True}"
SAVE_LEGACY_PKL="${SAVE_LEGACY_PKL:-True}"   # True => save old .pkl alongside orbax

START_SEED="${START_SEED:-0}"
NUM_SEEDS="${NUM_SEEDS:-5}"

TOTAL_TIMESTEPS_PER_SEED="${TOTAL_TIMESTEPS_PER_SEED:-3000000000}"  # 3000M per seed
NUM_CKPTS="${NUM_CKPTS:-3}"                                            # ckpt_id: 0,1,2
TIMESTEPS_PER_CKPT="${TIMESTEPS_PER_CKPT:-$((TOTAL_TIMESTEPS_PER_SEED / NUM_CKPTS))}"

if (( TIMESTEPS_PER_CKPT * NUM_CKPTS != TOTAL_TIMESTEPS_PER_SEED )); then
  echo "Error: TOTAL_TIMESTEPS_PER_SEED (${TOTAL_TIMESTEPS_PER_SEED}) must be divisible by NUM_CKPTS (${NUM_CKPTS})."
  echo "Current TIMESTEPS_PER_CKPT=${TIMESTEPS_PER_CKPT}, product=$((TIMESTEPS_PER_CKPT * NUM_CKPTS))"
  exit 1
fi

echo "=============================================="
echo "Running IPPO general (CEC repo)"
echo "ENV_NAME=${ENV_NAME}"
echo "LAYOUT=${LAYOUT}"
echo "RANDOM_RESET=${RANDOM_RESET}"
echo "RANDOM_RESET_FN=${RANDOM_RESET_FN}"
echo "WANDB_MODE=${WANDB_MODE}"
echo "WANDB_PROJECT=${WANDB_PROJECT}"
echo "WANDB_ENTITY=${WANDB_ENTITY}"
echo "START_SEED=${START_SEED}, NUM_SEEDS=${NUM_SEEDS}"
echo "TOTAL_TIMESTEPS_PER_SEED=${TOTAL_TIMESTEPS_PER_SEED}"
echo "TIMESTEPS_PER_CKPT=${TIMESTEPS_PER_CKPT}, NUM_CKPTS=${NUM_CKPTS}"
echo "OVERWRITE_CKPT=${OVERWRITE_CKPT}"
echo "SAVE_LEGACY_PKL=${SAVE_LEGACY_PKL}"
echo "=============================================="

# W&B auth setup (same style as ex-overcookedv2 launcher)
if [[ -f "${WANDB_KEY_FILE}" ]]; then
  export WANDB_API_KEY
  WANDB_API_KEY="$(cat "${WANDB_KEY_FILE}")"
  if command -v wandb >/dev/null 2>&1; then
    wandb login "${WANDB_API_KEY}" >/dev/null 2>&1 || true
  fi
  echo "[INFO] Loaded W&B API key from ${WANDB_KEY_FILE}"
else
  echo "[WARN] W&B key file not found: ${WANDB_KEY_FILE}"
fi

for ((offset=0; offset<NUM_SEEDS; offset++)); do
  seed=$((START_SEED + offset))
  echo ""
  echo "########## Seed ${seed} ##########"

  for ((ckpt=0; ckpt<NUM_CKPTS; ckpt++)); do
    echo "[Seed ${seed}] Running ckpt_id=${ckpt} (${TIMESTEPS_PER_CKPT} steps chunk)"

    # Keep MAX_TRAIN_STEPS aligned with chunk size for LR/reward schedules.
    "${PYTHON_BIN}" baselines/CEC/ippo_general.py \
      ENV_NAME=${ENV_NAME} \
      ENV_KWARGS.layout=${LAYOUT} \
      ENV_KWARGS.random_reset=${RANDOM_RESET} \
      ENV_KWARGS.random_reset_fn=${RANDOM_RESET_FN} \
      TOTAL_TIMESTEPS=${TIMESTEPS_PER_CKPT} \
      MAX_TRAIN_STEPS=${TIMESTEPS_PER_CKPT} \
      TRAIN_KWARGS.ckpt_id=${ckpt} \
      TRAIN_KWARGS.overwrite_ckpt=${OVERWRITE_CKPT} \
      TRAIN_KWARGS.save_legacy_pkl=${SAVE_LEGACY_PKL} \
      SEED=${seed} \
      GRAPH_NET=${GRAPH_NET} \
      ENTITY=${WANDB_ENTITY} \
      PROJECT=${WANDB_PROJECT} \
      WANDB_MODE=${WANDB_MODE}
  done
done

echo ""
echo "Done. Each seed ran ${NUM_CKPTS} chunks x ${TIMESTEPS_PER_CKPT} timesteps."
