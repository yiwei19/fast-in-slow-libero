#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


def patch_fis_vla_init(root: Path) -> bool:
    target = root / "external" / "Fast-in-Slow" / "vla" / "__init__.py"
    if not target.exists():
        return False

    patched = """from .action_tokenizer import ActionTokenizer

# Inference only needs ActionTokenizer. The dataset stack pulls in TensorFlow / RLDS
# dependencies that are unnecessary for bridge-time evaluation imports.
try:
    from .materialize import get_vla_dataset_and_collator
    from .datasets.rlds.utils.data_utils import save_dataset_statistics
except Exception:
    get_vla_dataset_and_collator = None
    save_dataset_statistics = None
"""
    target.write_text(patched, encoding="utf-8")
    return True


def patch_robosuite_macros() -> bool:
    try:
        import robosuite  # type: ignore
    except Exception:
        return False

    robosuite_root = Path(robosuite.__file__).resolve().parent
    for name in ["macros.py", "macros_private.py"]:
        path = robosuite_root / name
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        if "CACHE_NUMBA = True" in content:
            content = content.replace("CACHE_NUMBA = True", "CACHE_NUMBA = False")
            path.write_text(content, encoding="utf-8")
    return True


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fis_ok = patch_fis_vla_init(root)
    robo_ok = patch_robosuite_macros()
    print(f"patched Fast-in-Slow vla/__init__.py: {fis_ok}")
    print(f"patched robosuite numba cache settings: {robo_ok}")


if __name__ == "__main__":
    main()

