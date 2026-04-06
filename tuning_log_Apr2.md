# FiS on LIBERO Tuning Log

Project path:
`/root/autodl-tmp/fis-work/fis-libero`

Goal:
- Improve `libero_spatial` task 0 success from 0 to non-zero

Run command:
```bash
conda run --no-capture-output -n fis-libero bash -lc 'cd /root/autodl-tmp/fis-work/fis-libero && export MUJOCO_GL=egl && export PYOPENGL_PLATFORM=egl && export HF_ENDPOINT=https://hf-mirror.com && export HF_HOME=/root/.cache/huggingface && python -u scripts/eval_fis_on_libero.py --suite libero_spatial --task-id 0 --checkpoint /root/autodl-tmp/fis-work/fis-libero/fisvla_run/checkpoints/fisvla_pretrain.pt'

## Experiment Table

| Trial | Task | translation_clip | rotation_clip | gripper_binary_threshold | fx | fy | cx | cy | cfg_scale | success | reward_sum | steps | elapsed_sec | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T1 | 0 | 0.03 | 0.15 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 36.7931 | reduced action scale + lower gripper threshold |
| T2 | 0 | 0.03 | 0.15 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.77 | pointcloud intrinsics test |
| T3 | 0 | 0.02 | 0.10 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 36.174 | smaller action clips |
| T1 | 0 | 0.03 | 0.15 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 36.7415 | auto sweep |
| T4 | 0 | 0.03 | 0.15 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 36.3513 | auto sweep |
| T5 | 0 | 0.03 | 0.1 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.8335 | auto sweep |
| T8 | 0 | 0.03 | 0.1 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.7327 | auto sweep |
| T9 | 0 | 0.02 | 0.15 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.0115 | auto sweep |
| T12 | 0 | 0.02 | 0.15 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.8603 | auto sweep |
| T13 | 0 | 0.02 | 0.1 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 38.244 | auto sweep |
| T16 | 0 | 0.02 | 0.1 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.542 | auto sweep |
| T1 | 0 | 0.03 | 0.15 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.4453 | auto sweep |
| T4 | 0 | 0.03 | 0.15 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.7489 | auto sweep |
| T5 | 0 | 0.03 | 0.1 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.3719 | auto sweep |
| T8 | 0 | 0.03 | 0.1 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.5966 | auto sweep |
| T9 | 0 | 0.02 | 0.15 | 0.3 | 112.0 | 112.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.6296 | auto sweep |
| T12 | 0 | 0.02 | 0.15 | 0.3 | 140.0 | 140.0 | 112.0 | 112.0 | 1.0 | 0 | 0.0 | 300 | 37.488 | auto sweep |
| T1 | 0 | 0.01 | 0.05 | 0.1 | 80.0 | 80.0 | 104.0 | 104.0 | 1.0 | 0 | 0.0 | 300 | 36.9859 | auto sweep |
| T2 | 0 | 0.01 | 0.05 | 0.1 | 80.0 | 80.0 | 104.0 | 120.0 | 1.0 | 0 | 0.0 | 300 | 37.4026 | auto sweep |
| T3 | 0 | 0.01 | 0.05 | 0.1 | 80.0 | 80.0 | 120.0 | 104.0 | 1.0 | 0 | 0.0 | 300 | 37.381 | auto sweep |
| T4 | 0 | 0.01 | 0.05 | 0.1 | 80.0 | 80.0 | 120.0 | 120.0 | 1.0 | 0 | 0.0 | 300 | 37.8727 | auto sweep |
| T17 | 0 | 0.01 | 0.05 | 0.1 | 140.0 | 140.0 | 104.0 | 104.0 | 1.0 | 0 | 0.0 | 300 | 37.4863 | auto sweep |
| T18 | 0 | 0.01 | 0.05 | 0.1 | 140.0 | 140.0 | 104.0 | 120.0 | 1.0 | 0 | 0.0 | 300 | 37.5697 | auto sweep |
| T19 | 0 | 0.01 | 0.05 | 0.1 | 140.0 | 140.0 | 120.0 | 104.0 | 1.0 | 0 | 0.0 | 300 | 37.9556 | auto sweep |
| T_NEXT | 0 | 0.03 | 0.05 | 0.1 | 140.0 | 140.0 | 104.0 | 104.0 | 1.0 | 0 | 0.0 | 300 | 36.0394 | raise translation clip after action saturation diagnosis |
