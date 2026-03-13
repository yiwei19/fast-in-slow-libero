from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import imageio.v2 as imageio
import numpy as np

from fis_libero_bridge.logging_utils import get_logger
from fis_libero_bridge.utils import ensure_dir, summarize_array


@dataclass
class EpisodeResult:
    suite_name: str
    task_id: int
    task_name: str
    episode_index: int
    success: bool
    reward_sum: float
    steps: int
    language: str
    init_state_id: int
    elapsed_sec: float
    video_path: Optional[str]
    debug_trace: List[Dict[str, Any]]


def run_episode(
    env,
    task_spec,
    config,
    obs_adapter,
    action_adapter,
    fis_policy,
    initial_obs: Dict[str, Any],
    episode_index: int,
    video_dir: Optional[Path] = None,
) -> EpisodeResult:
    logger = get_logger("rollout", config.runtime.debug)
    frames: List[np.ndarray] = []
    obs = initial_obs
    reward_sum = 0.0
    success = False
    debug_trace: List[Dict[str, Any]] = []
    input_ids = None
    slow_latent = None
    start = time.time()

    for step_idx in range(config.libero.max_steps):
        adapted = obs_adapter.adapt(obs, task_spec.language)
        fis_step = fis_policy.infer(adapted.fis_inputs, step_idx, input_ids, slow_latent)
        input_ids, slow_latent = fis_step.input_ids, fis_step.slow_latent_embedding

        if config.runtime.debug:
            logger.debug("raw LIBERO obs keys: %s", adapted.metadata["raw_obs_keys"])
            logger.debug("FiS input keys: %s", sorted(adapted.fis_inputs.keys()))
            logger.debug("FiS output summary: %s", fis_step.output_summary)

        for chunk_idx, fis_action in enumerate(fis_step.actions):
            env_action = action_adapter.adapt(fis_action)
            if config.runtime.debug:
                logger.debug("final action vector: %s", summarize_array("action", env_action))
            next_obs, reward, done, info = env.step(env_action)
            reward_sum += float(reward)
            success = success or bool(done) or bool(reward)
            debug_trace.append(
                {
                    "step": step_idx,
                    "chunk_index": chunk_idx,
                    "raw_obs_keys": adapted.metadata["raw_obs_keys"],
                    "fis_input_keys": sorted(adapted.fis_inputs.keys()),
                    "fis_output_summary": fis_step.output_summary,
                    "env_action": env_action.tolist(),
                    "reward": float(reward),
                    "done": bool(done),
                }
            )
            if video_dir is not None and "agentview_image" in next_obs:
                frames.append(np.asarray(next_obs["agentview_image"]))
            obs = next_obs
            if success:
                break
        if success:
            break

    video_path = None
    if video_dir is not None and frames:
        ensure_dir(video_dir)
        video_path = str(video_dir / f"{task_spec.task_name}_ep{episode_index:03d}.mp4")
        imageio.mimsave(video_path, frames, fps=config.runtime.video_fps)

    return EpisodeResult(
        suite_name=task_spec.suite_name,
        task_id=task_spec.task_id,
        task_name=task_spec.task_name,
        episode_index=episode_index,
        success=success,
        reward_sum=reward_sum,
        steps=step_idx + 1,
        language=task_spec.language,
        init_state_id=config.libero.init_state_id,
        elapsed_sec=time.time() - start,
        video_path=video_path,
        debug_trace=debug_trace,
    )
