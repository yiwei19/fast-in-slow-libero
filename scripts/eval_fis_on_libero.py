#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from fis_libero_bridge.adapters.action_adapter import FisActionAdapter
from fis_libero_bridge.adapters.libero_env_adapter import LiberoEnvAdapter
from fis_libero_bridge.adapters.obs_adapter import LiberoObservationAdapter
from fis_libero_bridge.config import load_config
from fis_libero_bridge.evaluation.rollout import EpisodeResult, run_episode
from fis_libero_bridge.fis_policy import FisPolicyAdapter
from fis_libero_bridge.logging_utils import get_logger
from fis_libero_bridge.utils import ensure_dir, ensure_repo_imports, normalize_task_ids, save_csv, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Fast-in-Slow on LIBERO tasks.")
    parser.add_argument("--config", default="configs/libero_eval.yaml")
    parser.add_argument("--suite", default=None)
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    parser.add_argument("--first-k", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--sync-mode", action="store_true")
    parser.add_argument("--save-videos", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    overrides: Dict[str, Any] = {}
    if args.suite is not None:
        overrides.setdefault("libero", {})["suite"] = args.suite
    if args.checkpoint is not None:
        overrides.setdefault("fis", {})["checkpoint_path"] = args.checkpoint
    if args.output_dir is not None:
        overrides.setdefault("runtime", {})["output_dir"] = args.output_dir
    if args.dry_run:
        overrides.setdefault("runtime", {})["dry_run"] = True
    if args.debug:
        overrides.setdefault("runtime", {})["debug"] = True
    if args.sync_mode:
        overrides.setdefault("runtime", {})["sync_mode"] = True
    if args.save_videos:
        overrides.setdefault("runtime", {})["save_videos"] = True

    config = load_config(args.config, overrides=overrides)
    for token_name in ["hf_token.txt", "hf_token"]:
        token_path = Path.cwd() / token_name
        if not config.fis.hf_token and token_path.exists():
            config.fis.hf_token = token_path.read_text(encoding="utf-8").strip()
            break
    logger = get_logger("eval_fis_on_libero", config.runtime.debug)

    ensure_repo_imports(config.repos.fis_root, config.repos.libero_root)

    env_adapter = LiberoEnvAdapter(config)
    obs_adapter = LiberoObservationAdapter(config)
    action_adapter = FisActionAdapter(config)
    task_suite = env_adapter.get_task_suite()

    selected_task_id = args.task_id if args.task_id is not None else config.libero.task_id
    selected_task_ids = args.task_ids if args.task_ids is not None else config.libero.task_ids
    task_ids = normalize_task_ids(selected_task_id, selected_task_ids, args.first_k, task_suite.get_num_tasks())
    fis_policy = None
    if not config.runtime.dry_run:
        fis_policy = FisPolicyAdapter(config).load()

    output_dir = ensure_dir(config.runtime.output_dir)
    results_json_rows: List[Dict[str, Any]] = []
    results_csv_rows: List[Dict[str, Any]] = []

    for task_id in task_ids:
        task_spec = env_adapter.build_task_spec(task_id)
        logger.info(
            "task %s/%s | suite=%s | language=%s",
            task_spec.task_id,
            task_suite.get_num_tasks() - 1,
            task_spec.suite_name,
            task_spec.language,
        )
        env = env_adapter.create_env(task_spec)
        try:
            initial_obs = env_adapter.reset(env, task_spec)
            adapted = obs_adapter.adapt(initial_obs, task_spec.language)
            logger.info("dry boundary | raw obs keys=%s", adapted.metadata["raw_obs_keys"])
            logger.info("dry boundary | FiS input keys=%s", sorted(adapted.fis_inputs.keys()))
            if adapted.proprio_7d is not None:
                logger.info("dry boundary | proprio shape=%s", adapted.proprio_7d.shape)
            if adapted.point_cloud is not None:
                logger.info("dry boundary | point cloud shape=%s", adapted.point_cloud.shape)

            if config.runtime.dry_run:
                if config.fis.checkpoint_path:
                    fis_policy = FisPolicyAdapter(config).load()
                    fis_step = fis_policy.infer(adapted.fis_inputs, step_index=0)
                    logger.info("dry boundary | model output summary=%s", fis_step.output_summary)
                    logger.info("dry boundary | action batch shape=%s", fis_step.actions.shape)
                else:
                    logger.info("dry_run requested without checkpoint; skipped model forward pass.")
                continue

            for episode_index in range(config.libero.episodes_per_task):
                if episode_index > 0:
                    initial_obs = env_adapter.reset(env, task_spec)
                result = run_episode(
                    env=env,
                    task_spec=task_spec,
                    config=config,
                    obs_adapter=obs_adapter,
                    action_adapter=action_adapter,
                    fis_policy=fis_policy,
                    initial_obs=initial_obs,
                    episode_index=episode_index,
                    video_dir=output_dir / "videos" if config.runtime.save_videos else None,
                )
                result_dict = asdict(result)
                results_json_rows.append(result_dict)
                results_csv_rows.append(
                    {
                        "suite_name": result.suite_name,
                        "task_id": result.task_id,
                        "task_name": result.task_name,
                        "episode_index": result.episode_index,
                        "success": int(result.success),
                        "reward_sum": result.reward_sum,
                        "steps": result.steps,
                        "language": result.language,
                        "init_state_id": result.init_state_id,
                        "elapsed_sec": round(result.elapsed_sec, 4),
                        "video_path": result.video_path or "",
                    }
                )
                logger.info(
                    "result | task=%s | episode=%s | success=%s | reward_sum=%.3f | steps=%d",
                    result.task_name,
                    episode_index,
                    result.success,
                    result.reward_sum,
                    result.steps,
                )
        finally:
            env_adapter.close(env)

    if not config.runtime.dry_run:
        save_json(output_dir / "results.json", results_json_rows)
        save_csv(output_dir / "results.csv", results_csv_rows)


if __name__ == "__main__":
    main()
