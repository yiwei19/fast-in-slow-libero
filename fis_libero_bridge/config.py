from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class RepoConfig:
    fis_root: str = "external/Fast-in-Slow"
    libero_root: str = "external/LIBERO"


@dataclass
class CameraConfig:
    names: List[str] = field(default_factory=lambda: ["agentview", "robot0_eye_in_hand"])
    height: int = 224
    width: int = 224
    depth: bool = False
    render_camera: str = "agentview"


@dataclass
class LiberoConfig:
    suite: str = "libero_spatial"
    task_id: Optional[int] = 0
    task_ids: List[int] = field(default_factory=list)
    task_order_index: int = 0
    init_state_id: int = 0
    seed: int = 0
    max_steps: int = 300
    episodes_per_task: int = 1
    control_freq: int = 20
    horizon: int = 1000
    controller: str = "OSC_POSE"


@dataclass
class FisConfig:
    checkpoint_path: str = ""
    hf_token: Optional[str] = None
    use_diff: bool = True
    use_ar: bool = False
    training_mode: str = "async"
    slow_fast_ratio: int = 4
    llm_middle_layer: int = 30
    training_diffusion_steps: int = 100
    ddim_steps: int = 4
    cfg_scale: float = 1.5
    action_chunk: int = 1
    model_action_steps: int = 0
    load_pointcloud: bool = False
    pointcloud_pos: str = "fast"
    use_robot_state: bool = True
    angle_delta: bool = False
    lang_subgoals_exist: bool = False
    unnorm_key: str = "rlbench"


@dataclass
class PointCloudConfig:
    mode: str = "disabled"
    num_points: int = 1024
    depth_scale: float = 1.0
    fx: Optional[float] = None
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    depth_key: str = "agentview_depth"
    rgb_key: str = "agentview_image"


@dataclass
class ActionConfig:
    mode: str = "delta_pose_osc"
    translation_clip: float = 0.05
    rotation_clip: float = 0.25
    gripper_open_value: float = 1.0
    gripper_close_value: float = -1.0
    gripper_binary_threshold: float = 0.5
    lib_gripper_open_threshold: float = 0.04


@dataclass
class RuntimeConfig:
    device: str = "cuda:0"
    dtype: str = "float32"
    save_videos: bool = False
    video_fps: int = 20
    output_dir: str = "outputs/fis_libero_eval"
    debug: bool = False
    dry_run: bool = False
    sync_mode: bool = False
    step_dummy_after_set_init: int = 5


@dataclass
class BridgeConfig:
    repos: RepoConfig = field(default_factory=RepoConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    libero: LiberoConfig = field(default_factory=LiberoConfig)
    fis: FisConfig = field(default_factory=FisConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> BridgeConfig:
    with open(path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if overrides:
        payload = _merge_dict(payload, overrides)
    defaults = asdict(BridgeConfig())
    payload = _merge_dict(defaults, payload)
    return BridgeConfig(
        repos=RepoConfig(**payload["repos"]),
        camera=CameraConfig(**payload["camera"]),
        libero=LiberoConfig(**payload["libero"]),
        fis=FisConfig(**payload["fis"]),
        pointcloud=PointCloudConfig(**payload["pointcloud"]),
        action=ActionConfig(**payload["action"]),
        runtime=RuntimeConfig(**payload["runtime"]),
    )
