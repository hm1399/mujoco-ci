"""Small, editable starting points for the first model comparison."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from mujoco_ci.config import ConfigError, parse_config_dict

PROFILES = ("model-stability", "locomotion", "manipulation", "custom")


def init_config(
    scene: str,
    profile: str,
    output: Path,
    controller: str | None = None,
    attitude_body: str | None = None,
    evaluator: str | None = None,
) -> None:
    if not scene.startswith("builtin:"):
        scene = os.path.relpath(Path(scene).resolve(), output.resolve().parent)
    monitor = profile == "locomotion" or attitude_body is not None
    settings = {"mjcf": scene, "monitor_attitude": monitor}
    if attitude_body:
        settings["attitude_body"] = attitude_body
    rules = {}
    if profile != "custom":
        rules["max_penetration_m"] = {"max_delta": 0.003}
    if profile == "locomotion":
        rules["attitude_instability_rate"] = {"max_delta": 0.0}
    if evaluator and evaluator not in ("auto", "stability"):
        rules["success_rate"] = {"max_drop": 0.0}
    raw = {
        "schema_version": 1,
        "name": profile,
        "mode": "git_worktree",
        "scene": settings,
        "simulation": {
            "seeds": [0, 1, 2, 3, 4],
            "max_steps": 300,
            "reset_noise_qpos": 0.001,
            "reset_noise_qvel": 0.001,
        },
        "task": {"evaluator": evaluator or "stability"},
        "candidate": {"controller": controller},
        "gate": rules,
    }
    config = parse_config_dict(raw, output.parent)
    config.resolve_mjcf_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(
                "# Example tolerances. Calibrate with accepted changes before blocking PRs.\n"
            )
            yaml.safe_dump(raw, stream, sort_keys=False)
    except FileExistsError as exc:
        raise ConfigError(f"Refusing to overwrite {output}. Choose a new --output.") from exc
    print(f"Created {output}. Compare your working copy with a tracked revision:")
    print(f'mujoco-ci run --config "{output}" --baseline-ref HEAD')
    if controller:
        print(
            "If this YAML is new, specify the reference controller or baseline.params "
            "before comparing (use {} to select defaults)."
        )
    if not rules:
        print("No gate rules yet. This profile only monitors the selected metrics.")
