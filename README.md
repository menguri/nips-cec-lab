# Cross-Environment Cooperation Enables Zero-shot Multi-agent Coordination
Repository with environment and training scripts for paper *Cross-Environment Cooperation Enables Zero-shot Multi-agent Coordination* (Jha et. al, 2025)

Environment Code and Scripts based on [JaxMARL](https://github.com/FLAIROx/JaxMARL) repository.

## Installation

```bash
python3 -m venv .venv
./scripts/bootstrap_venv.sh
```

## Usage

All scripts are in the `baselines/CEC/` directory.
Customize the config file in `baselines/CEC/config/ippo_final.yaml` and run:

```bash
python baselines/CEC/ippo_general.py
```

### Important defaults

- `ENV_KWARGS.random_reset=False` means **single-task (SK)** training.
- `ENV_KWARGS.random_reset=True` means **CEC/IK-style** training.
- For Overcooked runs, set:
  - `ENV_NAME=overcooked`
  - `ENV_KWARGS.layout=<layout_name>` (for example `cramped_room_9`)

### Train for 30M timesteps

Use `TOTAL_TIMESTEPS=30000000`. It is recommended to also set `MAX_TRAIN_STEPS=30000000` so schedules are aligned.

```bash
python baselines/CEC/ippo_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset=True \
  ENV_KWARGS.random_reset_fn=reset_all \
  TOTAL_TIMESTEPS=30000000 \
  MAX_TRAIN_STEPS=30000000 \
  SEED=0 \
  WANDB_MODE=disabled
```

### Continue from checkpoints

- `TRAIN_KWARGS.ckpt_id=0`: fresh run.
- `TRAIN_KWARGS.ckpt_id>0`: loads checkpoint `ckpt_id - 1` and continues.
- Checkpoint format defaults to `TRAIN_KWARGS.ckpt_format=orbax` (directory checkpoint, ex-overcookedv2 style).
- If you need old `.pkl` files for legacy scripts, set `TRAIN_KWARGS.save_legacy_pkl=True`.

### Cross-play evaluation (`test_general.py`)

`test_general.py` is an evaluation script. It loads models for a target checkpoint and computes rewards for all seed pairs (cross-play matrix), then saves a CSV.
It now supports both checkpoint types:
- prefers `TRAIN_KWARGS.ckpt_format` (default `orbax`)
- automatically falls back to legacy `.pkl` if needed
- writes ex-overcookedv2-style `reward_summary_cross.csv` (with `cross-i_j` labels and `mean` rows)
- default model-seed range is `TEST_KWARGS.num_model_seeds=5`

```bash
python baselines/CEC/test_general.py \
  ENV_NAME=overcooked \
  ENV_KWARGS.layout=cramped_room_9 \
  ENV_KWARGS.random_reset_fn=reset_all \
  TEST_KWARGS.ik=False \
  TRAIN_KWARGS.ckpt_id=15 \
  GRAPH_NET=True
```

Outputs are saved under:

`ckpts/ippo/{ENV_NAME}/{layout}/ik{...}/{random_reset_fn}/graph{...}/`

### Multi-layout cross-play factory (`run_cross_eval_factory.sh`)

Use this script to run multiple layouts sequentially and export results to layout-specific folders:

```bash
cd /home/mlic/mingukang/cec-zero-shot
bash baselines/CEC/run_cross_eval_factory.sh \
  --gpu 0 \
  --layouts cramped_room_9,counter_circuit_9,forced_coord_9,asymm_advantages_9,coord_ring_9 \
  --ckpt-id 2 \
  --model-ik False \
  --num-steps 400 \
  --num-model-seeds 5 \
  --num-trajs-csv 100 \
  --run-viz \
  --num-trajs-viz 2 \
  --output-root /home/mlic/mingukang/cec-zero-shot/cross_eval_outputs
```

`NUM_STEPS` default is `100` (from config). Use `--num-steps` to override per evaluation run.

Output structure:
- `<output_root>/<layout>/csv/`
  - `<layout>_...csv` (raw pair rewards)
  - `<layout>_reward_summary_cross_ckpt...csv`
  - `reward_summary_cross.csv` (latest canonical name)
- `<output_root>/<layout>/cross/`
  - GIF files per `(seed_i, seed_j, traj_k)` when `--run-viz` is enabled

For a longer runbook, see `CEC_RUN_REPORT.md`.

## Environment Code

The Dual Destination and Overcooked procedurally generated environments can be found in the `jaxmarl/environments/` directory under the `ToyCoop` and `overcooked` subdirectories respectively.
