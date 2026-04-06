from __future__ import annotations

from typing import Iterable

import numpy as np

from fis_libero_bridge.logging_utils import get_logger


class FisActionAdapter:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__, config.runtime.debug)

    def adapt(self, fis_action: np.ndarray) -> np.ndarray:
        action = np.asarray(fis_action, dtype=np.float32).reshape(-1)
        if action.shape != (7,):
            raise AssertionError(
                f"Expected a single FiS action with shape (7,), got {action.shape}. "
                "If the model returned an action chunk, select one row before calling the adapter."
            )
        if self.config.action.mode != "delta_pose_osc":
            raise ValueError(f"Unsupported action.mode='{self.config.action.mode}'.")

        out = action.copy()
        out[:3] = np.clip(out[:3], -self.config.action.translation_clip, self.config.action.translation_clip)
        out[3:6] = np.clip(out[3:6], -self.config.action.rotation_clip, self.config.action.rotation_clip)
        out[6] = (
            self.config.action.gripper_open_value
            if out[6] >= self.config.action.gripper_binary_threshold
            else self.config.action.gripper_close_value
        )

        if not np.all(np.isfinite(out)):
            raise ValueError(f"Non-finite FiS action encountered: {out}")
        return out

