"""Built-in MuJoCo benchmark scenes and reference controllers."""

from __future__ import annotations

from pathlib import Path

from mujoco_ci.benchmarks.controllers import (
    BALANCE_BOT_XML,
    DegradedController,
    HealthyController,
)

BUILTIN_SCENES: dict[str, Path] = {
    "balance_bot": BALANCE_BOT_XML,
}


def resolve_builtin_scene(spec: str) -> Path:
    """Resolve a 'builtin:<name>' scene identifier to its XML file path."""
    name = spec.removeprefix("builtin:").strip()
    if name not in BUILTIN_SCENES:
        available = ", ".join(sorted(BUILTIN_SCENES))
        raise ValueError(f"Unknown builtin scene '{name}'. Available: {available}")
    return BUILTIN_SCENES[name]


__all__ = [
    "BALANCE_BOT_XML",
    "BUILTIN_SCENES",
    "DegradedController",
    "HealthyController",
    "resolve_builtin_scene",
]
