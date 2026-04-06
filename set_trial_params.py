#!/usr/bin/env python3
from pathlib import Path
import re
import sys

cfg = Path("/root/autodl-tmp/fis-work/fis-libero/configs/libero_eval.yaml")

if len(sys.argv) != 9:
    print("Usage: python set_trial_params.py <translation_clip> <rotation_clip> <gripper_binary_threshold> <fx> <fy> <cx> <cy> <cfg_scale>")
    sys.exit(1)

translation_clip, rotation_clip, gripper_binary_threshold, fx, fy, cx, cy, cfg_scale = sys.argv[1:]

text = cfg.read_text()

patterns = {
    "translation_clip": translation_clip,
    "rotation_clip": rotation_clip,
    "gripper_binary_threshold": gripper_binary_threshold,
    "fx": fx,
    "fy": fy,
    "cx": cx,
    "cy": cy,
    "cfg_scale": cfg_scale,
}

for key, value in patterns.items():
    text_new = re.sub(rf"(^\s*{re.escape(key)}\s*:\s*).*$", rf"\g<1>{value}", text, flags=re.M)
    if text_new == text:
        print(f"[warn] key not found: {key}")
    text = text_new

cfg.write_text(text)
print("[ok] updated", cfg)
print(text)
