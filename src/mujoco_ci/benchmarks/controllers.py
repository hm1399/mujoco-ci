"""Built-in benchmark controllers for mujoco-ci self-testing and examples."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

BALANCE_BOT_XML = Path(__file__).resolve().parent / "balance_bot.xml"


class HealthyController:
    """Smooth PD controller that moves the cart to target_x while keeping the pole upright."""

    def __init__(
        self,
        target_x: float = 0.50,
    ) -> None:
        self.target_x = float(target_x)
        self._idx_x = 0
        self._idx_theta = 2
        self._vidx_x = 0
        self._vidx_theta = 2

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        _ = seed
        jid_x = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cart_x")
        jid_theta = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pole_hinge")
        self._idx_x = int(model.jnt_qposadr[jid_x]) if jid_x >= 0 else 0
        self._idx_theta = int(model.jnt_qposadr[jid_theta]) if jid_theta >= 0 else 2
        self._vidx_x = int(model.jnt_dofadr[jid_x]) if jid_x >= 0 else 0
        self._vidx_theta = int(model.jnt_dofadr[jid_theta]) if jid_theta >= 0 else 2

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray:
        _ = (model, step_idx)
        x = float(data.qpos[self._idx_x])
        xdot = float(data.qvel[self._vidx_x])
        theta = float(data.qpos[self._idx_theta])
        thetadot = float(data.qvel[self._vidx_theta])

        # Smooth PD control: reaches target in ~1.2-1.5s with low torque & energy
        u_cart = np.clip(1.65 * (self.target_x - x) - 0.65 * xdot, -0.75, 0.75)
        u_pole = np.clip(-1.80 * theta - 0.40 * thetadot, -0.80, 0.80)

        return np.array([u_cart, u_pole], dtype=np.float64)


class DegradedController:
    """Intentionally regressed controller for CI gate testing.

    Modes:
    - "combined" (default): high-torque oscillation + destabilized pole + hard bumper/floor impact.
    - "high_torque": reaches target slowly while saturating actuators (high torque & energy).
    - "diverge": injects NaN control after a few steps to verify unconditional divergence guard.
    """

    def __init__(self, mode: str = "combined", target_x: float = 0.50) -> None:
        self.mode = str(mode)
        self.target_x = float(target_x)
        self._idx_x = 0
        self._idx_theta = 2
        self._vidx_x = 0
        self._vidx_theta = 2

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        _ = seed
        jid_x = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cart_x")
        jid_theta = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pole_hinge")
        self._idx_x = int(model.jnt_qposadr[jid_x]) if jid_x >= 0 else 0
        self._idx_theta = int(model.jnt_qposadr[jid_theta]) if jid_theta >= 0 else 2
        self._vidx_x = int(model.jnt_dofadr[jid_x]) if jid_x >= 0 else 0
        self._vidx_theta = int(model.jnt_dofadr[jid_theta]) if jid_theta >= 0 else 2

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        step_idx: int,
    ) -> np.ndarray:
        _ = model
        x = float(data.qpos[self._idx_x])
        xdot = float(data.qvel[self._vidx_x])
        theta = float(data.qpos[self._idx_theta])
        thetadot = float(data.qvel[self._vidx_theta])

        if self.mode == "diverge":
            if step_idx >= 15:
                return np.array([float("nan"), 0.0], dtype=np.float64)
            return np.array([0.5, 0.0], dtype=np.float64)

        if self.mode == "high_torque":
            osc = 1.8 * np.sin(0.35 * step_idx)
            u_cart = np.clip(2.2 * (self.target_x - x) - 0.15 * xdot + osc, -2.5, 2.5)
            u_pole = np.clip(-2.2 * theta - 0.10 * thetadot, -2.5, 2.5)
            return np.array([u_cart, u_pole], dtype=np.float64)

        # Default "combined": drives cart hard into bumper & destabilizes pole onto the floor
        u_cart = 2.5 if step_idx < 140 else -2.5 * np.sign(np.sin(0.15 * step_idx) + 1e-6)
        u_pole = np.clip(
            2.2 * np.sign(theta if abs(theta) > 1e-4 else 1.0) + 1.5 * theta, -2.5, 2.5
        )
        return np.array([u_cart, u_pole], dtype=np.float64)
