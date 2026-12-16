"""Example thin ONNX policy wrapper for mujoco-ci (zero PyTorch in core package).

Install `onnxruntime` in your own project environment (or pass `extra-deps: onnxruntime`
to the mujoco-ci GitHub Action), then point `candidate.controller` in `mujoco-ci.yaml` to:

    candidate:
      controller: examples/onnx_controller.py:OnnxPolicyController
      params:
        model_path: policies/balance_policy.onnx
        action_scale: 1.0
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


class OnnxPolicyController:
    """Thin onnxruntime InferenceSession adapter implementing mujoco-ci ControllerProtocol."""

    def __init__(
        self,
        model_path: str,
        input_name: str | None = None,
        action_scale: float = 1.0,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OnnxPolicyController. "
                "Install it in your project (e.g. `uv pip install onnxruntime`)."
            ) from exc

        onnx_file = Path(model_path)
        if not onnx_file.is_file():
            raise FileNotFoundError(f"ONNX policy file not found: {onnx_file}")

        self._session = ort.InferenceSession(
            str(onnx_file),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = input_name or self._session.get_inputs()[0].name
        self._action_scale = float(action_scale)

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        _ = (model, data, seed)

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray:
        _ = step_idx
        obs = np.concatenate([data.qpos, data.qvel]).astype(np.float32)[None, :]
        outputs = self._session.run(None, {self._input_name: obs})
        action = np.asarray(outputs[0], dtype=np.float64).reshape(-1) * self._action_scale
        return action[: model.nu]
