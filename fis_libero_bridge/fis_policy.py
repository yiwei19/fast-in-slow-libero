from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from fis_libero_bridge.logging_utils import get_logger


@dataclass
class FisStepResult:
    actions: np.ndarray
    raw_output: Any
    output_summary: Dict[str, Any]
    input_ids: Any = None
    slow_latent_embedding: Any = None


class FisPolicyAdapter:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__, config.runtime.debug)
        self.model = None

    def load(self):
        if not self.config.fis.checkpoint_path:
            raise ValueError("fis.checkpoint_path must be set before loading the FiS model.")

        from models import load_vla

        self.model = load_vla(
            self.config.fis.checkpoint_path,
            load_for_training=False,
            future_action_window_size=int(self.config.fis.model_action_steps),
            hf_token=self.config.fis.hf_token,
            use_diff=1 if self.config.fis.use_diff else 0,
            diffusion_steps=self.config.fis.training_diffusion_steps,
            llm_middle_layer=self.config.fis.llm_middle_layer,
            training_mode=self.config.fis.training_mode,
            load_pointcloud=self.config.fis.load_pointcloud,
            pointcloud_pos=self.config.fis.pointcloud_pos,
            action_chunk=self.config.fis.action_chunk,
            load_state=self.config.fis.use_robot_state,
            lang_subgoals_exist=self.config.fis.lang_subgoals_exist,
        )
        runtime_dtype = str(self.config.runtime.dtype).lower()
        if runtime_dtype in {"bfloat16", "bf16"}:
            self.logger.info("casting FiS VLM to bfloat16 before moving to device")
            self.model.vlm = self.model.vlm.to(torch.bfloat16)
        elif runtime_dtype in {"float16", "fp16"}:
            self.logger.info("casting FiS VLM to float16 before moving to device")
            self.model.vlm = self.model.vlm.to(torch.float16)
        self.model.to(self.config.runtime.device).eval()
        return self

    def get_predict_mode(self) -> str:
        if self.config.fis.use_diff and self.config.fis.use_ar:
            return "diff+ar"
        if self.config.fis.use_diff:
            return "diff"
        if self.config.fis.use_ar:
            return "ar"
        raise ValueError("At least one of fis.use_diff or fis.use_ar must be enabled.")

    def infer(
        self,
        fis_inputs: Dict[str, Any],
        step_index: int,
        cached_input_ids=None,
        cached_slow_latent=None,
    ) -> FisStepResult:
        if self.model is None:
            raise RuntimeError("FiS model is not loaded.")

        predict_mode = self.get_predict_mode()
        use_async = not self.config.runtime.sync_mode
        refresh_slow = (step_index % int(self.config.fis.slow_fast_ratio) == 0) or cached_input_ids is None

        # Resolve optional inputs.
        # image_right_* / image_left_* are intentionally NOT populated by
        # the observation adapter because the pretrained checkpoint was
        # trained with camera_view="head_slow,head_fast" only.
        # Passing extra camera images would inject untrained vision tokens
        # into the LLM sequence, corrupting action-token extraction.
        # Similarly, point_cloud is only passed when load_pointcloud is
        # True in *both* the training config and the bridge config.
        pc_slow = fis_inputs.get("point_cloud") if self.config.fis.pointcloud_pos == "slow" else None
        pc_fast = fis_inputs.get("point_cloud") if self.config.fis.pointcloud_pos == "fast" else None

        if use_async and predict_mode == "diff":
            if refresh_slow:
                cached_input_ids, cached_slow_latent = self.model.slow_system_forward(
                    image_head_slow=fis_inputs.get("image_head_slow"),
                    image_right_slow=None,
                    image_left_slow=None,
                    point_cloud=pc_slow,
                    instruction=fis_inputs["instruction"],
                    unnorm_key=self.config.fis.unnorm_key,
                    cur_robot_state=fis_inputs.get("cur_robot_state"),
                )
            # NOTE: fast_system_forward does not implement CFG noise-doubling
            # or forward_with_cfg, so cfg_scale must be 1.0 (disabled) to
            # avoid the chunk(2) ValueError in sample_diffusion.
            raw_output = self.model.fast_system_forward(
                image_head_fast=fis_inputs.get("image_head_fast"),
                image_right_fast=None,
                image_left_fast=None,
                slow_latent_embedding=cached_slow_latent,
                input_ids=cached_input_ids,
                point_cloud=pc_fast,
                unnorm_key=self.config.fis.unnorm_key,
                cfg_scale=1.0,
                use_ddim=True,
                num_ddim_steps=int(self.config.fis.ddim_steps),
                action_dim=7,
                cur_robot_state=fis_inputs.get("cur_robot_state"),
                predict_mode="diff",
            )
        else:
            raw_output = self.model.predict_action(
                image_head_slow=fis_inputs.get("image_head_slow"),
                image_head_fast=fis_inputs.get("image_head_fast"),
                image_right_slow=None,
                image_right_fast=None,
                image_left_slow=None,
                image_left_fast=None,
                point_cloud=fis_inputs.get("point_cloud"),
                instruction=fis_inputs["instruction"],
                unnorm_key=self.config.fis.unnorm_key,
                cfg_scale=float(self.config.fis.cfg_scale),
                use_ddim=True,
                num_ddim_steps=int(self.config.fis.ddim_steps),
                action_dim=7,
                cur_robot_state=fis_inputs.get("cur_robot_state"),
                predict_mode=predict_mode,
            )

        actions = self._select_actions(raw_output, predict_mode)
        return FisStepResult(
            actions=actions,
            raw_output=raw_output,
            output_summary=self._summarize_output(raw_output),
            input_ids=cached_input_ids,
            slow_latent_embedding=cached_slow_latent,
        )

    def _select_actions(self, raw_output: Any, predict_mode: str) -> np.ndarray:
        if predict_mode == "diff":
            actions = raw_output
        elif predict_mode == "ar":
            actions = raw_output[0]
        elif predict_mode == "diff+ar":
            actions = raw_output[0]
        else:
            raise ValueError(f"Unsupported predict_mode='{predict_mode}'.")
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[-1] != 7:
            raise AssertionError(f"Expected FiS actions with last dim 7, got {actions.shape}.")
        return actions

    def _summarize_output(self, raw_output: Any) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"type": type(raw_output).__name__}
        if isinstance(raw_output, tuple):
            summary["tuple_len"] = len(raw_output)
            summary["items"] = [self._tensorish_summary(item) for item in raw_output]
        else:
            summary["items"] = [self._tensorish_summary(raw_output)]
        return summary

    def _tensorish_summary(self, value: Any) -> Dict[str, Any]:
        if value is None:
            return {"kind": "none"}
        if isinstance(value, str):
            return {"kind": "str", "preview": value[:120]}
        if isinstance(value, np.ndarray):
            return {"kind": "ndarray", "shape": list(value.shape)}
        if torch.is_tensor(value):
            return {"kind": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
        return {"kind": type(value).__name__}
