"""Blender 4.x synthetic event-camera simulation suite for Prophesee EVK3 (IMX636)."""

from __future__ import annotations

__all__ = [
    "ALL_ROPE_CLASSES",
    "DAMAGED_CLASSES",
    "INTACT_CLASSES",
]

INTACT_CLASSES: tuple[str, ...] = ("intact", "splice_ok")
DAMAGED_CLASSES: tuple[str, ...] = (
    "fray_chafing",
    "cut_strand",
    "core_out",
    "necking_melt",
)
ALL_ROPE_CLASSES: tuple[str, ...] = INTACT_CLASSES + DAMAGED_CLASSES
