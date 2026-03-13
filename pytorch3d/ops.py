"""Minimal subset of pytorch3d.ops required for Fast-in-Slow import on RGB-only runs."""

from __future__ import annotations

import torch


def sample_farthest_points(points: torch.Tensor, K: int):
    """Compatibility stub.

    Fast-in-Slow immediately overwrites the returned indices with random samples in the
    current point-cloud processor code path, so this implementation only needs to satisfy
    import-time and shape contracts for RGB-only / pointcloud-disabled runs.
    """

    if points.ndim != 3:
        raise ValueError(f"Expected points with shape (B, N, C), got {tuple(points.shape)}")
    batch, num_points, channels = points.shape
    k = min(int(K), num_points)
    idx = torch.arange(k, device=points.device).unsqueeze(0).repeat(batch, 1)
    sampled = points[:, :k, :]
    return sampled, idx
