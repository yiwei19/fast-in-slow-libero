# FiS-LIBERO Integration

This workspace adds a standalone bridge for running Fast-in-Slow evaluation on LIBERO without rewriting either upstream repository.

## Verified Upstream Entry Points

Fast-in-Slow:
- Inference entrypoint for RLBench evaluation lives in [scripts/sim.py](/Users/ve/Documents/Research/Fast-in-Slow/scripts/sim.py).
- Checkpoint loading flows through [models/load.py](/Users/ve/Documents/Research/Fast-in-Slow/models/load.py) via `load_vla(...)`, which calls `FiSvla.from_pretrained(...)`.
- FiS model inference methods live in [models/vlas/fisvla.py](/Users/ve/Documents/Research/Fast-in-Slow/models/vlas/fisvla.py):
  - `predict_action(...)`
  - `slow_system_forward(...)`
  - `fast_system_forward(...)`
- FiS inference expects:
  - PIL images, passed as `image_head_fast`, optional `image_head_slow`, and optional wrist/side views.
  - `instruction` as a string.
  - `cur_robot_state` as a 7D proprio vector when enabled.
  - `point_cloud` as an `(N, 3)` float array when enabled.
  - Internally, the methods transform images into a `pixel_values` dict keyed like `head_fast_dino`, `head_fast_siglip`, `right_fast_dino`, and similar slow-view keys.
- FiS returns unnormalized 7D action chunks from diffusion mode. In [scripts/sim.py](/Users/ve/Documents/Research/Fast-in-Slow/scripts/sim.py), those 7 values are treated as delta pose plus gripper before being converted to RLBench’s absolute-pose action API.

LIBERO:
- Task suite lookup lives in [libero/libero/benchmark/__init__.py](/Users/ve/Documents/Research/LIBERO_repo/libero/libero/benchmark/__init__.py) via `benchmark.get_benchmark_dict()`.
- Environment wrapper lives in [libero/libero/envs/env_wrapper.py](/Users/ve/Documents/Research/LIBERO_repo/libero/libero/envs/env_wrapper.py) via `OffScreenRenderEnv`.
- Task reset and fixed benchmark init-state APIs are:
  - `task_suite.get_task(task_id)`
  - `task_suite.get_task_init_states(task_id)`
  - `env.reset()`
  - `env.set_init_state(init_state)`
- LIBERO action stepping uses the robosuite-backed `step(action)` path. In [libero/libero/envs/bddl_base_domain.py](/Users/ve/Documents/Research/LIBERO_repo/libero/libero/envs/bddl_base_domain.py), OSC pose control uses a 7D action.
- LIBERO provides task language through `task.language` and `env.language_instruction`.
- LIBERO observations used by its own data pipeline include:
  - `agentview_image`
  - `robot0_eye_in_hand_image`
  - `robot0_gripper_qpos`
  - `robot0_joint_pos`
  - `robot0_eef_pos`
  - `robot0_eef_quat`
  - optional depth keys if enabled

## Bridge Architecture

The bridge lives in `fis_libero_bridge/` and keeps upstream repos unmodified:
- `fis_libero_bridge/adapters/libero_env_adapter.py`: task suite lookup, env creation, reset, and fixed init-state handling.
- `fis_libero_bridge/adapters/obs_adapter.py`: LIBERO observation to FiS input conversion, including 7D proprio conversion and optional depth-to-point-cloud reconstruction.
- `fis_libero_bridge/adapters/action_adapter.py`: FiS 7D delta-pose output to LIBERO OSC_POSE action vector.
- `fis_libero_bridge/fis_policy.py`: thin wrapper around upstream `load_vla`, `predict_action`, `slow_system_forward`, and `fast_system_forward`.
- `fis_libero_bridge/evaluation/rollout.py`: async and sync rollout execution with debug traces and optional video saving.
- [scripts/eval_fis_on_libero.py](/Users/ve/Documents/Research/3.8/scripts/eval_fis_on_libero.py): CLI for dry runs and task evaluation.
- [configs/libero_eval.yaml](/Users/ve/Documents/Research/3.8/configs/libero_eval.yaml): editable defaults.
- [scripts/setup_fis_libero.sh](/Users/ve/Documents/Research/3.8/scripts/setup_fis_libero.sh): clone and installation bootstrap.

## Why The Mapping Looks Like This

Observation mapping:
- FiS expects PIL image inputs and constructs its own `pixel_values` tensor dict internally.
- The bridge maps `agentview_image` to FiS `image_head_fast` and `image_head_slow`.
- The bridge maps `robot0_eye_in_hand_image` to FiS `image_right_fast` and `image_right_slow`.
- FiS uses a 7D robot-state path. LIBERO does not expose that exact format directly, so the bridge builds:
  - `robot0_eef_pos` `(3,)`
  - quaternion-to-axis-angle from `robot0_eef_quat` `(3,)`
  - binary gripper-open scalar from `robot0_gripper_qpos` `(1,)`
  - concatenated into `(7,)`
- Point clouds are disabled by default. If LIBERO depth is enabled and intrinsics are supplied in YAML, the bridge reconstructs an `(N, 3)` point cloud. Otherwise it runs in RGB+state compatibility mode.

Action mapping:
- FiS diffusion inference returns 7D delta-pose-plus-gripper actions in its RLBench evaluation script before RLBench-specific absolute-pose conversion.
- LIBERO’s default `OSC_POSE` controller also consumes 7D end-effector delta control.
- The bridge therefore passes FiS actions through as:
  - translation delta `(3,)`
  - rotation delta `(3,)`
  - gripper `(1,)`
- It adds clipping and explicit gripper binarization to catch mismatches early.

Control loop:
- Async mode mirrors FiS’s intended behavior for diffusion inference:
  - refresh System 2 every `fis.slow_fast_ratio` steps
  - run System 1 every step using cached slow latent state
- Sync mode falls back to a single `predict_action(...)` call each step for easier debugging.

## Setup

1. Clone and bootstrap dependencies:

```bash
bash scripts/setup_fis_libero.sh
```

2. Edit [configs/libero_eval.yaml](/Users/ve/Documents/Research/3.8/configs/libero_eval.yaml):
- set `repos.fis_root`
- set `repos.libero_root`
- set `fis.checkpoint_path`
- optionally enable depth point cloud reconstruction

3. Install the bridge package:

```bash
pip install -e .
```

## Run Guide

Dry run without model forward pass:

```bash
python scripts/eval_fis_on_libero.py --dry-run
```

Dry run with checkpoint and interface shape logging:

```bash
python scripts/eval_fis_on_libero.py \
  --dry-run \
  --debug \
  --checkpoint /absolute/path/to/fis/checkpoints/latest-checkpoint.pt
```

Evaluate one task:

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_spatial \
  --task-id 0 \
  --checkpoint /absolute/path/to/fis/checkpoints/latest-checkpoint.pt
```

Evaluate the first 3 tasks in a suite:

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_object \
  --first-k 3 \
  --checkpoint /absolute/path/to/fis/checkpoints/latest-checkpoint.pt
```

Evaluate all tasks in a suite and save videos:

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_goal \
  --checkpoint /absolute/path/to/fis/checkpoints/latest-checkpoint.pt \
  --save-videos
```

Debug synchronous baseline:

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_spatial \
  --task-id 0 \
  --checkpoint /absolute/path/to/fis/checkpoints/latest-checkpoint.pt \
  --sync-mode \
  --debug
```

Outputs:
- `outputs/fis_libero_eval/results.json`
- `outputs/fis_libero_eval/results.csv`
- `outputs/fis_libero_eval/videos/` when enabled

## Unresolved Assumptions To Verify Manually

1. FiS proprio semantics:
The upstream RLBench script passes a 7D state-like vector into `cur_robot_state`, but the training stats live inside the checkpoint. The bridge assumes FiS expects absolute EEF position, axis-angle orientation, and binary gripper state.

2. FiS normalization key:
The bridge uses `unnorm_key=rlbench` because upstream RLBench evaluation hardcodes it. If your checkpoint was trained with a different statistics key, this must be changed.

3. LIBERO controller convention:
The bridge assumes LIBERO `OSC_POSE` expects `[dx, dy, dz, dax, day, daz, gripper]`. That matches robosuite convention, but you should verify on your local robosuite version if the arm appears unstable.

4. View assignment:
The bridge maps `agentview` to FiS “head” and `eye_in_hand` to FiS “right”. FiS supports multiple views, but the upstream RLBench script only uses one front view by default.

5. Point cloud reconstruction:
LIBERO does not expose camera intrinsics in this bridge. If you enable `depth_to_pointcloud`, you must provide valid intrinsics and confirm the camera frame matches FiS expectations.

6. Video naming:
The current rollout helper writes one MP4 per task path and should be extended if you want multiple episodes saved separately per task.

7. Dependency coexistence:
FiS currently targets a newer PyTorch stack than the older LIBERO README. You may need to pin a working shared environment manually if robosuite, mujoco, and FiS model dependencies conflict.

