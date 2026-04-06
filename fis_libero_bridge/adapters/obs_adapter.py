from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from fis_libero_bridge.logging_utils import get_logger


def quaternion_xyzw_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
    """Legacy conversion — kept for reference but no longer used by the bridge."""
    quat = np.asarray(quat_xyzw, dtype=np.float32)
    quat = quat / (np.linalg.norm(quat) + 1e-8)
    w = np.clip(quat[3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 0.0))
    if s < 1e-6:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        axis = quat[:3] / s
    return axis * angle


def quaternion_xyzw_to_rpy(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to Roll-Pitch-Yaw Euler angles.

    RTX dataset proprio uses RPY convention:
      roll  ∈ [-π,   π  ]   (dim 3 in proprio)
      pitch ∈ [-π/2, π/2]   (dim 4 in proprio)
      yaw   ∈ [-π,   π  ]   (dim 5 in proprio)

    This matches the dataset_statistics.json q01/q99 ranges exactly.
    The previous axis-angle conversion produced a different 3D rotation
    representation that does not match the training data.
    """
    q = np.asarray(quat_xyzw, dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-8)
    x, y, z, w = q[0], q[1], q[2], q[3]

    # Roll (rotation about x-axis)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (rotation about y-axis)
    sinp = 2.0 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (rotation about z-axis)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw], dtype=np.float32)


@dataclass
class AdaptedObservation:
    raw_obs: Dict[str, Any]
    fis_inputs: Dict[str, Any]
    proprio_7d: Optional[np.ndarray]
    point_cloud: Optional[np.ndarray]
    metadata: Dict[str, Any]


class LiberoObservationAdapter:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__, config.runtime.debug)

    def adapt(self, raw_obs: Dict[str, Any], instruction: str) -> AdaptedObservation:
        rgb = self._get_required_image(raw_obs, "agentview_image")
        wrist = raw_obs.get("robot0_eye_in_hand_image")

        proprio = self._build_proprio(raw_obs) if self.config.fis.use_robot_state else None
        point_cloud = self._build_point_cloud(raw_obs)

        fis_inputs: Dict[str, Any] = {
            "image_head_fast": Image.fromarray(rgb),
            "instruction": instruction,
            "cur_robot_state": proprio,
            "point_cloud": point_cloud,
        }
        if not self.config.runtime.sync_mode:
            fis_inputs["image_head_slow"] = Image.fromarray(rgb)

        # NOTE: Wrist camera images are intentionally NOT passed to FiS.
        # The model was trained with camera_view="head_slow,head_fast" only
        # (RTX dataset config has wrist=None).  Injecting extra image tokens
        # changes the LLM sequence length and corrupts action-token extraction
        # in fast_system_infer_forward (prismatic.py:1207-1259).
        if wrist is not None:
            self.logger.debug(
                "wrist image available (%s) but NOT sent to FiS (not in training views)",
                wrist.shape,
            )

        metadata = {
            "raw_obs_keys": sorted(raw_obs.keys()),
            "rgb_shape": tuple(rgb.shape),
            "wrist_shape": tuple(wrist.shape) if wrist is not None else None,
            "point_cloud_shape": None if point_cloud is None else tuple(point_cloud.shape),
        }

        return AdaptedObservation(
            raw_obs=raw_obs,
            fis_inputs=fis_inputs,
            proprio_7d=proprio,
            point_cloud=point_cloud,
            metadata=metadata,
        )

    def _get_required_image(self, raw_obs: Dict[str, Any], key: str) -> np.ndarray:
        if key not in raw_obs:
            raise KeyError(
                f"LIBERO observation is missing '{key}'. Available keys: {sorted(raw_obs.keys())}. "
                "The bridge currently requires at least agentview RGB."
            )
        image = raw_obs[key]
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected RGB image at '{key}', got shape {image.shape}.")
        return image

    def _build_proprio(self, raw_obs: Dict[str, Any]) -> np.ndarray:
        missing = [key for key in ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"] if key not in raw_obs]
        if missing:
            raise KeyError(
                f"Cannot build FiS 7D proprio because LIBERO obs is missing {missing}. "
                f"Available keys: {sorted(raw_obs.keys())}"
            )
        eef_pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32)
        # FiS/RTX uses Roll-Pitch-Yaw Euler angles, NOT axis-angle.
        # Evidence: dataset_statistics.json proprio dims 3-5 have ranges
        # [-π, π], [-π/2, π/2], [-π, π] which uniquely identifies RPY.
        rpy = quaternion_xyzw_to_rpy(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32))
        gripper_qpos = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)
        gripper_open = float(np.mean(np.abs(gripper_qpos)) > self.config.action.lib_gripper_open_threshold)
        proprio = np.concatenate([eef_pos, rpy, np.array([gripper_open], dtype=np.float32)], axis=0)
        if proprio.shape != (7,):
            raise AssertionError(f"Expected FiS proprio shape (7,), got {proprio.shape}.")
        return proprio

    def _build_point_cloud(self, raw_obs: Dict[str, Any]) -> Optional[np.ndarray]:
        mode = self.config.pointcloud.mode
        if mode == "disabled":
            return None
        if mode == "depth_to_pointcloud":
            return self._depth_to_point_cloud(raw_obs)
        raise ValueError(f"Unsupported pointcloud.mode='{mode}'.")

    def _depth_to_point_cloud(self, raw_obs: Dict[str, Any]) -> np.ndarray:
        depth_key = self.config.pointcloud.depth_key
        rgb_key = self.config.pointcloud.rgb_key
        if depth_key not in raw_obs:
            raise KeyError(
                f"pointcloud.mode=depth_to_pointcloud requires '{depth_key}' in LIBERO obs, but it was not found. "
                "Use pointcloud.mode=disabled for RGB+state compatibility mode."
            )
        if any(getattr(self.config.pointcloud, key) is None for key in ["fx", "fy", "cx", "cy"]):
            raise ValueError(
                "Depth point cloud reconstruction requires pointcloud.fx, fy, cx, and cy in the YAML config."
            )

        depth = np.asarray(raw_obs[depth_key], dtype=np.float32) * float(self.config.pointcloud.depth_scale)
        rgb = np.asarray(raw_obs.get(rgb_key)) if rgb_key in raw_obs else None
        mask = depth > 0
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise ValueError(f"Depth map '{depth_key}' has no positive pixels; cannot reconstruct point cloud.")

        z = depth[ys, xs]
        x = (xs - float(self.config.pointcloud.cx)) * z / float(self.config.pointcloud.fx)
        y = (ys - float(self.config.pointcloud.cy)) * z / float(self.config.pointcloud.fy)
        points = np.stack([x, y, z], axis=-1)

        target = int(self.config.pointcloud.num_points)
        if len(points) >= target:
            indices = np.linspace(0, len(points) - 1, target).astype(np.int64)
        else:
            indices = np.concatenate(
                [np.arange(len(points)), np.random.choice(len(points), size=target - len(points), replace=True)]
            )
        points = points[indices].astype(np.float32)
        if points.shape != (target, 3):
            raise AssertionError(f"Expected point cloud shape {(target, 3)}, got {points.shape}.")
        return points

