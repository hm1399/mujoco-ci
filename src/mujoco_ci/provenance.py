"""Comparison contract and source metadata, shared by live and snapshot runs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib import util
from pathlib import Path

import mujoco
import numpy as np

from mujoco_ci import __version__
from mujoco_ci.config import ConfigError, RunConfig
from mujoco_ci.controller import project_imports


def _digest(path: Path) -> str:
    return "sha256:" + sha256(path.read_bytes()).hexdigest()


def _origin(spec: str | None, base: Path) -> str | None:
    if not spec or ":" not in spec or spec.startswith("builtin:"):
        return None
    entry = spec.rsplit(":", 1)[0].strip()
    if entry.endswith(".py") or "/" in entry:
        path = base / entry
    else:
        info = util.find_spec(entry)
        if not info or not info.origin:
            return None
        path = Path(info.origin)
    return _digest(path) if path.is_file() else None


def comparison(config: RunConfig, model: mujoco.MjModel) -> dict:
    with project_imports(config.config_dir):
        task = asdict(config.task)
        task["code"] = _origin(config.task.evaluator, config.config_dir)
        if config.task.evaluator == "builtin:balance_bot":
            task["target_x"] = float(model.geom("target_marker").pos[0])
        metrics = {
            k: {**asdict(v), "code": _origin(v.function, config.config_dir)}
            for k, v in config.metrics.items()
        }
    return json.loads(
        json.dumps(
            {
                "metric_version": 2,
                "simulation": asdict(config.simulation),
                "task": task,
                "metrics": metrics,
                "timestep": float(model.opt.timestep),
                "attitude_body": config.scene.attitude_body,
                "monitor_attitude": config.scene.monitor_attitude,
                "ignore_geom_pairs": config.scene.ignore_geom_pairs,
                "engine": mujoco.__version__,
                "numpy": np.__version__,
                "platform": platform.system() + "-" + platform.machine(),
                "python": list(sys.version_info[:2]),
            },
            allow_nan=False,
        )
    )


def check_compatible(expected: dict, actual: dict) -> None:
    if not isinstance(actual, dict) or not actual:
        raise ConfigError(
            "Baseline lacks a comparison contract. Regenerate it with the current CLI."
        )
    changed = [
        name
        for name in sorted(set(expected) | set(actual))
        if expected.get(name) != actual.get(name)
    ]
    if changed:
        raise ConfigError("Incompatible comparison settings: " + ", ".join(changed))


def describe(
    config: RunConfig,
    model: mujoco.MjModel,
    spec: str | None,
    params: dict,
    *,
    commit: str | None = None,
) -> dict:
    if commit is None:
        try:
            result = subprocess.run(
                ["git", "-C", str(config.config_dir), "rev-parse", "--verify", "HEAD"],
                text=True,
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                commit = result.stdout.strip()
        except FileNotFoundError:
            pass
    with project_imports(config.config_dir):
        ctrl_hash = _origin(spec, config.config_dir)
    return {
        "version": __version__,
        "commit": commit,
        "entrypoint": spec,
        "params": params,
        "controller_hash": ctrl_hash,
        "mjcf_hash": _digest(config.resolve_mjcf_path()),
        "comparison": comparison(config, model),
    }
