"""Turn the simulated Panda's first joint while holding the other home setpoints."""

import math

import mujoco
import numpy as np

TARGET_DEG = 70.0


class Sweep:
    def __init__(self, command_deg: float):
        self.end = math.radians(command_deg)

    def reset(self, model, data, seed):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        # Paired trials start at the same small offset from home.
        self.start = math.radians(np.random.default_rng(seed).uniform(-2.0, 2.0))
        data.joint("joint1").qpos[0] = self.start
        self.command = data.ctrl.copy()

    def step(self, model, data, step_idx):
        # A 1.2 s quintic sweep starts and ends with zero commanded velocity.
        u = min(data.time / 1.2, 1.0)
        self.command[0] = self.start + (self.end - self.start) * u**3 * (10 - 15 * u + 6 * u**2)
        return self.command


def joint_error_deg(model, data, step_idx) -> float:
    return abs(TARGET_DEG - math.degrees(data.joint("joint1").qpos[0]))


class HoldTarget:
    """Both controllers must settle at the same target for 25 consecutive steps."""

    def reset(self, model, data, seed):
        self.streak = 0

    def is_success(self, model, data, step_idx) -> bool:
        speed = abs(math.degrees(data.joint("joint1").qvel[0]))
        settled = joint_error_deg(model, data, step_idx) <= 1.0 and speed <= 5.0
        self.streak = self.streak + 1 if settled else 0
        return self.streak >= 25
