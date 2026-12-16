"""Controller protocol, dynamic loader, stateless callable adapter, and zero-input mode."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import mujoco
import numpy as np

from mujoco_ci.config import ConfigError


@contextmanager
def project_imports(base: Path) -> Iterator[None]:
    """Expose a project's Python modules identically to the CLI and the detached worker."""
    root = next((p for p in (base, *base.parents) if (p / ".git").exists()), base)
    paths = [str(p) for p in dict.fromkeys([base, root, root / "src"]) if p.is_dir()]
    old = sys.path[:]
    sys.path[:0] = paths
    try:
        yield
    finally:
        sys.path[:] = old


@runtime_checkable
class ControllerProtocol(Protocol):
    """Stateful controller interface expected by mujoco-ci."""

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None: ...

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray | None: ...


class ZeroInputController:
    """Built-in no-op controller for pure MJCF zero-input regression mode (`controller: null`)."""

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        _ = (model, seed)
        if data.ctrl.size > 0:
            data.ctrl[:] = 0.0

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray | None:
        _ = (data, step_idx)
        if model.nu == 0:
            return None
        return np.zeros(model.nu, dtype=np.float64)


class FunctionControllerAdapter:
    """Adapts a plain callable `fn(model, data, step_idx) -> np.ndarray | None`."""

    def __init__(
        self,
        fn: Callable[[mujoco.MjModel, mujoco.MjData, int], np.ndarray | None],
    ) -> None:
        self._fn = fn

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        _ = (model, data, seed)

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray | None:
        return self._fn(model, data, step_idx)


def _import_target(spec: str, base_dir: Path | None = None) -> Any:
    if ":" not in spec:
        raise ConfigError(
            f"Invalid controller entrypoint '{spec}'. Expected 'module.path:ObjectName' "
            "or 'path/to/file.py:ObjectName'."
        )
    module_or_path, attr_name = spec.rsplit(":", 1)
    module_or_path = module_or_path.strip()
    attr_name = attr_name.strip()
    if not module_or_path or not attr_name:
        raise ConfigError(f"Invalid controller entrypoint '{spec}'.")

    if module_or_path.endswith(".py") or "/" in module_or_path or "\\" in module_or_path:
        file_path = Path(module_or_path)
        if not file_path.is_absolute() and base_dir is not None:
            file_path = (base_dir / file_path).resolve()
        if not file_path.is_file():
            raise ConfigError(f"Controller script not found: {file_path}")
        mod_name = f"_mujoco_ci_ext_{file_path.stem}_{abs(hash(str(file_path)))}"
        file_spec = importlib.util.spec_from_file_location(mod_name, file_path)
        if file_spec is None or file_spec.loader is None:
            raise ConfigError(f"Unable to load controller module from '{file_path}'.")
        module = importlib.util.module_from_spec(file_spec)
        sys.modules[mod_name] = module
        try:
            file_spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
    else:
        try:
            module = importlib.import_module(module_or_path)
        except Exception as exc:
            raise ConfigError(
                f"Failed to import controller module '{module_or_path}': {exc}"
            ) from exc

    if not hasattr(module, attr_name):
        raise ConfigError(f"Controller attribute '{attr_name}' not found in '{module_or_path}'.")
    return getattr(module, attr_name)


def _looks_like_step_fn(obj: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) == 3 and positional[0].name in {"model", "m"}:
        return True
    return False


def load_controller(
    spec: str | None,
    params: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> Any:
    """Load a controller from an entrypoint spec or return ZeroInputController when None."""
    if spec is None:
        return ZeroInputController()

    kwargs = dict(params or {})
    target = _import_target(spec, base_dir=base_dir)

    # Already an instantiated controller object
    if not inspect.isclass(target) and hasattr(target, "step") and callable(target.step):
        if kwargs:
            raise ConfigError(
                f"Controller instance '{spec}' cannot accept params {sorted(kwargs)}."
            )
        return target

    # Class -> instantiate with **params
    if inspect.isclass(target):
        try:
            instance = target(**kwargs)
        except TypeError as exc:
            raise ConfigError(
                f"Failed to instantiate controller class '{spec}' with params {kwargs}: {exc}"
            ) from exc
        if not hasattr(instance, "step") or not callable(instance.step):
            raise ConfigError(f"Controller '{spec}' instance must implement a callable 'step'.")
        return instance

    # Callable: either a plain step(model, data, step_idx) function or a factory(**params)
    if callable(target):
        if not kwargs and _looks_like_step_fn(target):
            return FunctionControllerAdapter(target)
        try:
            produced = target(**kwargs)
        except TypeError as exc:
            if not kwargs:
                # Fallback: treat as stateless step callable if zero-arg factory invocation fails
                return FunctionControllerAdapter(target)
            raise ConfigError(
                f"Failed to call controller factory '{spec}' with params {kwargs}: {exc}"
            ) from exc
        if hasattr(produced, "step") and callable(produced.step):
            return produced
        if callable(produced):
            return FunctionControllerAdapter(produced)
        raise ConfigError(
            f"Controller factory '{spec}' returned unsupported object of type "
            f"{type(produced).__name__}."
        )

    raise ConfigError(
        f"Controller target '{spec}' must be a class, factory, callable, or controller instance."
    )
