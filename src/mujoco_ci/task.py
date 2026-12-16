"""Independent task scoring. Policies never supply an action to the evaluator."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

from mujoco_ci.config import ConfigError, CustomMetric, TaskConfig
from mujoco_ci.controller import _import_target


class BalanceTask:
    """Settle at the scene marker for consecutive physical steps."""

    def __init__(
        self,
        *,
        pos_tol: float = 0.05,
        vel_tol: float = 0.08,
        angle_tol_rad: float = 0.12,
        angular_velocity_tol: float = 0.25,
        settle_steps: int = 20,
    ):
        self.limits = (pos_tol, vel_tol, angle_tol_rad, angular_velocity_tol)
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in self.limits):
            raise ConfigError("Balance task tolerances must be finite and non-negative.")
        if type(settle_steps) is not int or settle_steps < 1:
            raise ConfigError("settle_steps must be a positive integer.")
        self.settle_steps = settle_steps

    def reset(self, model, data, seed):
        self.count = 0
        try:
            self.x = int(model.joint("cart_x").qposadr[0])
            self.dx = int(model.joint("cart_x").dofadr[0])
            self.a = int(model.joint("pole_hinge").qposadr[0])
            self.da = int(model.joint("pole_hinge").dofadr[0])
            self.goal = float(model.geom("target_marker").pos[0])
        except KeyError as exc:
            raise ConfigError("balance_bot requires cart_x, pole_hinge and target_marker.") from exc

    def is_success(self, model, data, step_idx):
        errors = (
            data.qpos[self.x] - self.goal,
            data.qvel[self.dx],
            data.qpos[self.a],
            data.qvel[self.da],
        )
        ok = all(abs(v) <= limit for v, limit in zip(errors, self.limits, strict=True))
        self.count = self.count + 1 if ok else 0
        return self.count >= self.settle_steps


def evaluator_for(task: TaskConfig, base: Path) -> Any:
    spec = task.evaluator
    if spec in ("auto", "stability"):
        return None
    if spec == "builtin:balance_bot":
        return BalanceTask(**task.params)
    target = _import_target(spec, base)
    if inspect.isclass(target):
        instance = target(**task.params)
        if not callable(getattr(instance, "is_success", None)):
            raise ConfigError("Task evaluator requires is_success(model, data, step_idx).")
        return instance
    if task.params or not callable(target):
        raise ConfigError("Use a class for a parameterized evaluator or a plain success function.")
    return target


def metric_functions(metrics: dict[str, CustomMetric], base: Path):
    functions = {}
    for name, spec in metrics.items():
        fn = _import_target(spec.function, base)
        if not callable(fn) or inspect.isclass(fn):
            raise ConfigError(f"{name} must be a metric function.")
        functions[name] = (fn, spec.reduce)
    return functions
