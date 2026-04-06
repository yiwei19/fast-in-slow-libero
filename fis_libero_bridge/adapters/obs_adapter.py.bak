from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from fis_libero_bridge.logging_utils import get_logger


def quaternion_xyzw_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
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
        self._debug_obs_count = 0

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
        if wrist is not None:
            wrist_image = Image.fromarray(wrist)
            fis_inputs["image_right_fast"] = wrist_image
            if not self.config.runtime.sync_mode:
                fis_inputs["image_right_slow"] = wrist_image


        metadata = {
            "raw_obs_keys": sorted(raw_obs.keys()),
            "rgb_shape": tuple(rgb.shape),
            "wrist_shape": tuple(wrist.shape) if wrist is not None else None,
            "point_cloud_shape": None if point_cloud is None else tuple(point_cloud.shape),
        }
        if self._debug_obs_count < 5:
            try:
                print(
                    "[diag][obs] %s",
                    {
                        "step": self._debug_obs_count,
                        "point_cloud_shape": None if point_cloud is None else tuple(point_cloud.shape),
                        "point_cloud_min": None if point_cloud is None else float(np.min(point_cloud)),
                        "point_cloud_max": None if point_cloud is None else float(np.max(point_cloud)),
                        "point_cloud_mean": None if point_cloud is None else float(np.mean(point_cloud)),
                        "point_cloud_nonzero": None if point_cloud is None else int(np.count_nonzero(point_cloud)),
                        "robot_state_shape": None if proprio is None else tuple(proprio.shape),
                        "robot_state_head": None if proprio is None else np.asarray(proprio).reshape(-1)[:8].tolist(),
                    },
                )
            except Exception as e:
                print(f"[diag][obs][error] %r", repr(e))
            self._debug_obs_count += 1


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
        axis_angle = quaternion_xyzw_to_axis_angle(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32))
        gripper_qpos = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)
        gripper_open = float(np.mean(np.abs(gripper_qpos)) > self.config.action.lib_gripper_open_threshold)

        proprio = np.concatenate([eef_pos, axis_angle, np.array([gripper_open], dtype=np.float32)], axis=0)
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
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        elif depth.ndim == 3:
            depth = depth[..., 0]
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

