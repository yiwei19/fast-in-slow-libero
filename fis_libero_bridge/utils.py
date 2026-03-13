from __future__ import annotations

import csv
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import yaml


def ensure_repo_imports(fis_root: str | Path, libero_root: str | Path) -> None:
    cwd = str(Path.cwd().resolve())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    mpl_config_dir = Path.cwd() / ".mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    hf_cache_dir = Path.cwd() / ".hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache_dir))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_cache_dir / "transformers"))
    if platform.system() == "Darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")

    required_roots = [Path(fis_root).resolve(), Path(libero_root).resolve()]
    missing = [str(root) for root in required_roots if not root.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing upstream repository roots: "
            + ", ".join(missing)
            + ". Run `bash scripts/setup_fis_libero.sh` or update repos.fis_root / repos.libero_root."
        )

    for root in required_roots:
        root_str = str(root)
        if root.exists() and root_str not in sys.path:
            sys.path.insert(0, root_str)

    _ensure_libero_config(required_roots[1])


def _ensure_libero_config(libero_root: Path) -> None:
    config_root = Path.cwd() / ".libero"
    config_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(config_root))

    config_file = config_root / "config.yaml"
    if config_file.exists():
        return

    benchmark_root = libero_root / "libero" / "libero"
    payload = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(libero_root / "datasets"),
        "assets": str(benchmark_root / "assets"),
    }
    with open(config_file, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def flatten_dict_shapes(payload: Dict[str, Any]) -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            nested = flatten_dict_shapes(value)
            for nested_key, nested_value in nested.items():
                flattened[f"{key}.{nested_key}"] = nested_value
        else:
            flattened[key] = getattr(value, "shape", None)
    return flattened


def save_json(path: str | Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def save_csv(path: str | Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def normalize_task_ids(task_id: int | None, task_ids: Iterable[int], first_k: int | None, total_tasks: int) -> List[int]:
    explicit = list(task_ids or [])
    if task_id is not None:
        return [task_id]
    if explicit:
        return explicit
    if first_k is not None:
        return list(range(min(first_k, total_tasks)))
    return list(range(total_tasks))


def summarize_array(name: str, value: np.ndarray | None) -> str:
    if value is None:
        return f"{name}=None"
    arr = np.asarray(value)
    return f"{name}.shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}"
