from __future__ import annotations

from typing import Iterable

import numpy as np

from fis_libero_bridge.logging_utils import get_logger


class FisActionAdapter:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__, config.runtime.debug)
        self._diag_count = 0

    def adapt(self, fis_action: np.ndarray) -> np.ndarray:
        action = np.asarray(fis_action, dtype=np.float32).reshape(-1)
        if action.shape != (7,):
            raise AssertionError(
                f"Expected a single FiS action with shape (7,), got {action.shape}. "
                "If the model returned an action chunk, select one row before calling the adapter."
            )
        if self.config.action.mode != "delta_pose_osc":
            raise ValueError(f"Unsupported action.mode='{self.config.action.mode}'.")

        raw = action.copy()
        out = action.copy()

        # Clip translation & rotation.
        # With translation_clip=1.0 / rotation_clip=1.0 this is effectively
        # a no-op safety guard; the model's unnormalized output already lives
        # in approx [-1, 1] which is what OSC_POSE expects.
        out[:3] = np.clip(out[:3], -self.config.action.translation_clip, self.config.action.translation_clip)
        out[3:6] = np.clip(out[3:6], -self.config.action.rotation_clip, self.config.action.rotation_clip)

        # Gripper: FiS unnormalization already binarizes dim-6 to {0, 1}.
        # Map to OSC_POSE convention: 1.0 = open, -1.0 = close.
        out[6] = (
            self.config.action.gripper_open_value
            if out[6] >= self.config.action.gripper_binary_threshold
            else self.config.action.gripper_close_value
        )

        if not np.all(np.isfinite(out)):
            raise ValueError(f"Non-finite FiS action encountered: {out}")

        # Diagnostic: log first few actions to verify scale
        if self._diag_count < 5:
            self.logger.info(
                "[action-diag] raw=%s  clipped=%s  trans_clip=%.2f  rot_clip=%.2f",
                np.array2string(raw, precision=4, suppress_small=True),
                np.array2string(out, precision=4, suppress_small=True),
                self.config.action.translation_clip,
                self.config.action.rotation_clip,
            )
            self._diag_count += 1

        return out

