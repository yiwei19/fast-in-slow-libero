#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 10 ]; then
  echo "Usage: ./run_task0_and_log.sh <trial_id> <translation_clip> <rotation_clip> <gripper_binary_threshold> <fx> <fy> <cx> <cy> <cfg_scale> <notes>"
  exit 1
fi

TRIAL_ID="$1"
TRAN="$2"
ROT="$3"
GRIP="$4"
FX="$5"
FY="$6"
CX="$7"
CY="$8"
CFG="$9"
shift 9
NOTES="$*"

PROJECT_ROOT="/root/autodl-tmp/fis-work/fis-libero"
RESULT_CSV="$PROJECT_ROOT/outputs/fis_libero_eval/results.csv"
LOG_MD="$PROJECT_ROOT/tuning_log.md"

cd "$PROJECT_ROOT"

conda run --no-capture-output -n fis-libero bash -lc \
'cd /root/autodl-tmp/fis-work/fis-libero && export MUJOCO_GL=egl && export PYOPENGL_PLATFORM=egl && export HF_ENDPOINT=https://hf-mirror.com && export HF_HOME=/root/.cache/huggingface && python -u scripts/eval_fis_on_libero.py --suite libero_spatial --task-id 0 --checkpoint /root/autodl-tmp/fis-work/fis-libero/fisvla_run/checkpoints/fisvla_pretrain.pt'

LAST_ROW="$(tail -n 1 "$RESULT_CSV")"
SUCCESS="$(echo "$LAST_ROW" | awk -F, '{print $5}')"
REWARD="$(echo "$LAST_ROW" | awk -F, '{print $6}')"
STEPS="$(echo "$LAST_ROW" | awk -F, '{print $7}')"
ELAPSED="$(echo "$LAST_ROW" | awk -F, '{print $10}')"

if ! grep -q '^## Experiment Table' "$LOG_MD"; then
  cat >> "$LOG_MD" <<'TABLE'

## Experiment Table

| Trial | Task | translation_clip | rotation_clip | gripper_binary_threshold | fx | fy | cx | cy | cfg_scale | success | reward_sum | steps | elapsed_sec | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
TABLE
fi

echo "| $TRIAL_ID | 0 | $TRAN | $ROT | $GRIP | $FX | $FY | $CX | $CY | $CFG | $SUCCESS | $REWARD | $STEPS | $ELAPSED | $NOTES |" >> "$LOG_MD"

echo
echo "[ok] appended to $LOG_MD"
tail -n 5 "$LOG_MD"
