"""Minimal dlimp compatibility stub for Fast-in-Slow inference-only bring-up."""

from __future__ import annotations


class _Transforms:
    def selective_tree_map(self, *args, **kwargs):
        raise RuntimeError("dlimp.transforms.selective_tree_map is unavailable in inference-only bridge mode.")

    def augment_image(self, *args, **kwargs):
        raise RuntimeError("dlimp.transforms.augment_image is unavailable in inference-only bridge mode.")

    def resize_image(self, *args, **kwargs):
        raise RuntimeError("dlimp.transforms.resize_image is unavailable in inference-only bridge mode.")

    def resize_depth_image(self, *args, **kwargs):
        raise RuntimeError("dlimp.transforms.resize_depth_image is unavailable in inference-only bridge mode.")


class DLataset:
    @classmethod
    def from_rlds(cls, *args, **kwargs):
        raise RuntimeError("dlimp.DLataset.from_rlds is unavailable in inference-only bridge mode.")

    @classmethod
    def sample_from_datasets(cls, *args, **kwargs):
        raise RuntimeError("dlimp.DLataset.sample_from_datasets is unavailable in inference-only bridge mode.")


def vmap(fn):
    def _wrapped(*args, **kwargs):
        raise RuntimeError("dlimp.vmap is unavailable in inference-only bridge mode.")

    return _wrapped


transforms = _Transforms()
