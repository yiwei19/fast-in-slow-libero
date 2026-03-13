from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from fis_libero_bridge.logging_utils import get_logger


@dataclass
class LiberoTaskSpec:
    suite_name: str
    task_id: int
    task_name: str
    language: str
    bddl_file: str
    init_states: np.ndarray


class LiberoEnvAdapter:
    def __init__(self, config):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self._benchmark_module = benchmark
        self._get_libero_path = get_libero_path
        self._env_cls = OffScreenRenderEnv
        self.config = config
        self.logger = get_logger(self.__class__.__name__, config.runtime.debug)

    def get_task_suite(self):
        benchmark_dict = self._benchmark_module.get_benchmark_dict()
        suite_name = self.config.libero.suite
        if suite_name not in benchmark_dict:
            raise KeyError(f"Unknown LIBERO suite '{suite_name}'. Available: {sorted(benchmark_dict.keys())}")
        return benchmark_dict[suite_name](self.config.libero.task_order_index)

    def build_task_spec(self, task_id: int) -> LiberoTaskSpec:
        suite = self.get_task_suite()
        task = suite.get_task(task_id)
        bddl_file = os.path.join(
            self._get_libero_path("bddl_files"),
            task.problem_folder,
            task.bddl_file,
        )
        init_states_path = os.path.join(
            self._get_libero_path("init_states"),
            task.problem_folder,
            task.init_states_file,
        )
        init_states = torch.load(init_states_path, weights_only=False)
        return LiberoTaskSpec(
            suite_name=self.config.libero.suite,
            task_id=task_id,
            task_name=task.name,
            language=task.language,
            bddl_file=bddl_file,
            init_states=init_states,
        )

    def create_env(self, task_spec: LiberoTaskSpec):
        env_args = {
            "bddl_file_name": task_spec.bddl_file,
            "camera_names": self.config.camera.names,
            "camera_heights": self.config.camera.height,
            "camera_widths": self.config.camera.width,
            "camera_depths": self.config.camera.depth,
            "controller": self.config.libero.controller,
            "control_freq": self.config.libero.control_freq,
            "horizon": self.config.libero.horizon,
            "render_camera": self.config.camera.render_camera,
        }
        env = self._env_cls(**env_args)
        env.seed(self.config.libero.seed)
        return env

    def reset(self, env, task_spec: LiberoTaskSpec, init_state_id: Optional[int] = None):
        init_state_id = self.config.libero.init_state_id if init_state_id is None else init_state_id
        if init_state_id >= len(task_spec.init_states):
            raise IndexError(
                f"Requested init_state_id={init_state_id}, but task '{task_spec.task_name}' only has "
                f"{len(task_spec.init_states)} fixed init states."
            )
        env.reset()
        obs = env.set_init_state(task_spec.init_states[init_state_id])
        dummy = np.zeros(7, dtype=np.float32)
        for _ in range(self.config.runtime.step_dummy_after_set_init):
            obs, _, _, _ = env.step(dummy)
        return obs

    def close(self, env) -> None:
        env.close()
