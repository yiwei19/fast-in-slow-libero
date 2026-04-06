# fast-in-slow-libero

Bridge code for running **Fast-in-Slow (FiS-VLA)** on **LIBERO** tasks with a minimal-adapter approach.

This repository does **not** vendor the two upstream projects. Instead, it:
- clones them into `external/`
- patches only the smallest pieces needed for inference bring-up
- keeps the integration logic in a separate bridge package

## Current Status

What is already working:
- LIBERO task lookup
- LIBERO environment creation and reset
- fixed benchmark init-state loading
- observation conversion from LIBERO to FiS-style inputs
- 7D proprio conversion
- async/sync rollout scaffolding
- checkpoint-backed FiS loader reaching model initialization
- FiS checkpoint download and local run layout

What is still external / user-dependent:
- Hugging Face access to `meta-llama/Llama-2-7b-hf`
- a valid `hf_token.txt`
- final full FiS forward pass after Llama access is accepted by HF

## Repository Structure

```text
.
├── configs/
│   └── libero_eval.yaml
├── dlimp/
│   └── __init__.py
├── fis_libero_bridge/
│   ├── adapters/
│   │   ├── action_adapter.py
│   │   ├── libero_env_adapter.py
│   │   └── obs_adapter.py
│   ├── evaluation/
│   │   └── rollout.py
│   ├── __init__.py
│   ├── config.py
│   ├── fis_policy.py
│   ├── logging_utils.py
│   └── utils.py
├── pytorch3d/
│   ├── __init__.py
│   └── ops.py
├── scripts/
│   ├── eval_fis_on_libero.py
│   ├── patch_runtime_compat.py
│   └── setup_fis_libero.sh
├── README.md
├── README_FIS_LIBERO.md
└── setup.py
```

## Design

The bridge is intentionally small and modular:
- `libero_env_adapter.py`: handles suite/task lookup, environment creation, reset, and init states
- `obs_adapter.py`: maps LIBERO observations into FiS input fields
- `action_adapter.py`: maps FiS 7D delta-pose outputs into LIBERO `OSC_POSE` actions
- `fis_policy.py`: thin wrapper around FiS `load_vla`, `predict_action`, `slow_system_forward`, and `fast_system_forward`
- `rollout.py`: async/sync rollout loop

The main script is:
- [scripts/eval_fis_on_libero.py](/Users/ve/Documents/Research/3.8/scripts/eval_fis_on_libero.py)

## Setup

### 1. Clone upstream repos

```bash
bash scripts/setup_fis_libero.sh
```

This clones:
- `external/Fast-in-Slow`
- `external/LIBERO`

### 2. Install the bridge

```bash
pip install -e .
```

### 3. Runtime compatibility patch

The setup script also runs:

```bash
python scripts/patch_runtime_compat.py
```

This currently does two things:
- patches `external/Fast-in-Slow/vla/__init__.py` so inference import does not drag in the full training dataset stack
- disables `robosuite` numba cache, which otherwise crashes in this environment

### 4. Download the FiS checkpoint

Expected local layout:

```text
fisvla_run/
├── config.json
├── dataset_statistics.json
└── checkpoints/
    └── fisvla_pretrain.pt
```

### 5. Put your HF token in:

```text
hf_token.txt
```

The script auto-loads:
- `hf_token.txt`
- or fallback `hf_token`

## Configuration

Main config file:
- [configs/libero_eval.yaml](/Users/ve/Documents/Research/3.8/configs/libero_eval.yaml)

Most important fields:

```yaml
repos:
  fis_root: external/Fast-in-Slow
  libero_root: external/LIBERO

libero:
  suite: libero_spatial
  task_id: 0

fis:
  checkpoint_path: /absolute/path/to/fisvla_pretrain.pt
  hf_token: null
  load_pointcloud: false
  use_diff: true
  use_ar: false

runtime:
  dry_run: false
  debug: false
  sync_mode: false
```

## What Has Been Configured Already

Already handled inside the bridge:
- workspace-local LIBERO config instead of writing to `~/.libero`
- workspace-local Hugging Face cache
- macOS `MUJOCO_GL=cgl` default
- dry-run mode
- debug logging of interface boundaries
- `hf_token.txt` auto-discovery

## What Is Not Fully Solved Yet

These are the real remaining setup dependencies, not code bugs:

1. **Gated Llama access**
FiS loads `meta-llama/Llama-2-7b-hf`. Your HF account and token must both have access.

2. **Point-cloud path**
The repository currently includes inference-only compatibility stubs for `pytorch3d` and `dlimp`.
That is enough for RGB + state bring-up, but not for full point-cloud training or production point-cloud inference.

3. **Final FiS forward-pass validation**
The bridge and loader now reach the gated Llama stage. Once HF access is accepted, rerun the same command below.

## How To Run

### A. Dry run without model forward pass

```bash
python scripts/eval_fis_on_libero.py --dry-run --debug
```

### B. Dry run with checkpoint

```bash
python scripts/eval_fis_on_libero.py \
  --dry-run \
  --debug \
  --checkpoint /absolute/path/to/fisvla_pretrain.pt
```

### C. Single-task evaluation

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_spatial \
  --task-id 0 \
  --checkpoint /absolute/path/to/fisvla_pretrain.pt
```

### D. Sync debug baseline

```bash
python scripts/eval_fis_on_libero.py \
  --suite libero_spatial \
  --task-id 0 \
  --checkpoint /absolute/path/to/fisvla_pretrain.pt \
  --sync-mode \
  --debug
```

## Upload Notes

This repository intentionally does **not** commit:
- `external/`
- `fisvla_run/`
- `hf_token.txt`
- `.hf_cache/`
- `.libero/`
- outputs

Those are local runtime artifacts and credentials.

## Reference

Upstream repositories:
- [Fast-in-Slow](https://github.com/CHEN-H01/Fast-in-Slow)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
