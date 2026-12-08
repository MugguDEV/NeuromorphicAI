"""Blender 4.x synthetic event-camera simulation suite for Prophesee EVK3 (IMX636)."""

from __future__ import annotations

__all__ = [
    "ALL_CABLE_TYPES",
    "ALL_ROPE_CLASSES",
    "CABLE_TYPE_ALIASES",
    "DAMAGED_CLASSES",
    "INTACT_CLASSES",
]

INTACT_CLASSES: tuple[str, ...] = ("intact", "splice_ok")
DAMAGED_CLASSES: tuple[str, ...] = (
    "partial_break",
    "kink_bend",
    "foreign_twig",
    "fray_chafing",
    "cut_strand",
    "core_out",
    "necking_melt",
)
ALL_ROPE_CLASSES: tuple[str, ...] = INTACT_CLASSES + DAMAGED_CLASSES

ALL_CABLE_TYPES: tuple[str, ...] = (
    "dyneema_braid_12",
    "kernmantle_sheathed",
    "twisted_3strand",
    "steel_wire_6strand",
)

CABLE_TYPE_ALIASES: dict[str, str] = {
    "braid_12": "dyneema_braid_12",
    "dyneema_braid_12": "dyneema_braid_12",
    "sheathed": "kernmantle_sheathed",
    "kernmantle_sheathed": "kernmantle_sheathed",
    "twisted_3strand": "twisted_3strand",
    "steel_wire_6strand": "steel_wire_6strand",
}
