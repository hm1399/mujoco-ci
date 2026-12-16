"""Deterministic physics metric collection and multi-seed aggregation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class StepTelemetry:
    """Per-step scalar telemetry for recording and diagnostics."""

    step_idx: int
    sim_time_s: float
    penetration_m: float
    peak_torque_nm: float
    control_power_w: float
    attitude_tilt_deg: float
    peak_force_n: float = 0.0
    custom: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Event:
    step: int
    time_s: float
    source: str = ""


@dataclass(frozen=True)
class EpisodeMetrics:
    """Deterministic metrics computed for a single simulation seed."""

    seed: int
    success: bool
    diverged: bool
    task_duration_s: float
    max_penetration_m: float
    peak_joint_torque_nm: float
    control_energy_j: float
    attitude_unstable: bool
    peak_tilt_deg: float
    unstable_step_ratio: float = 0.0
    peak_joint_force_n: float = 0.0
    steps_taken: int = 0
    termination_reason: str = ""
    success_source: str = "auto"
    events: dict[str, Event] = field(default_factory=dict)
    custom: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeMetrics:
        return cls(
            seed=int(data["seed"]),
            success=bool(data["success"]),
            diverged=bool(data["diverged"]),
            task_duration_s=float(data["task_duration_s"]),
            max_penetration_m=float(data["max_penetration_m"]),
            peak_joint_torque_nm=float(data["peak_joint_torque_nm"]),
            control_energy_j=float(data["control_energy_j"]),
            attitude_unstable=bool(data["attitude_unstable"]),
            peak_tilt_deg=float(data.get("peak_tilt_deg", 0.0)),
            unstable_step_ratio=float(data.get("unstable_step_ratio", 0.0)),
            peak_joint_force_n=float(data.get("peak_joint_force_n", 0)),
            steps_taken=int(data.get("steps_taken", 0)),
            termination_reason=data.get("termination_reason", ""),
            success_source=data.get("success_source", "auto"),
            events={name: Event(**ev) for name, ev in data.get("events", {}).items()},
            custom={k: float(v) for k, v in data.get("custom", {}).items()},
        )


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregated regression gate metrics across all configured seeds."""

    success_rate: float
    task_duration_s: float
    max_penetration_m: float
    peak_joint_torque_nm: float
    control_energy_j: float
    attitude_instability_rate: float
    diverged_count: int
    peak_joint_force_n: float = 0.0
    custom: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def get_metric(self, name: str) -> float:
        if name in self.custom:
            return self.custom[name]
        return float(getattr(self, name))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AggregateMetrics:
        return cls(
            success_rate=float(data["success_rate"]),
            task_duration_s=float(data["task_duration_s"]),
            max_penetration_m=float(data["max_penetration_m"]),
            peak_joint_torque_nm=float(data["peak_joint_torque_nm"]),
            control_energy_j=float(data["control_energy_j"]),
            attitude_instability_rate=float(data["attitude_instability_rate"]),
            diverged_count=int(data.get("diverged_count", 0)),
            peak_joint_force_n=float(data.get("peak_joint_force_n", 0)),
            custom={k: float(v) for k, v in data.get("custom", {}).items()},
        )


def resolve_attitude_body_id(model: mujoco.MjModel, body_name: str | None) -> int:
    """Resolve the body ID monitored for attitude stability."""
    if body_name is not None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"Attitude body '{body_name}' not found in MJCF model.")
        return int(bid)
    if model.nbody > 1:
        return 1
    return 0


def build_ignored_geom_pair_ids(
    model: mujoco.MjModel,
    ignore_geom_pairs: tuple[tuple[str, str], ...],
) -> frozenset[tuple[int, int]]:
    """Convert configured geom name pairs into canonical sorted (id_low, id_high) tuples."""
    pairs: set[tuple[int, int]] = set()
    for name_a, name_b in ignore_geom_pairs:
        gid_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name_a)
        gid_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name_b)
        if gid_a < 0:
            raise ValueError(f"Ignored contact geom '{name_a}' not found in MJCF model.")
        if gid_b < 0:
            raise ValueError(f"Ignored contact geom '{name_b}' not found in MJCF model.")
        pairs.add((min(int(gid_a), int(gid_b)), max(int(gid_a), int(gid_b))))
    return frozenset(pairs)


def is_state_finite(data: mujoco.MjData) -> bool:
    """Return True iff qpos, qvel, qfrc_actuator, and ctrl are all finite."""
    return bool(
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and np.all(np.isfinite(data.qfrc_actuator))
        and np.all(np.isfinite(data.ctrl))
    )


def compute_step_penetration(
    data: mujoco.MjData,
    ignored_geom_pairs: frozenset[tuple[int, int]] = frozenset(),
) -> float:
    """Compute maximum active non-excluded contact penetration depth (meters, >= 0)."""
    return deepest_contact(data, ignored_geom_pairs)[0]


def deepest_contact(
    data: mujoco.MjData, ignored_geom_pairs: frozenset[tuple[int, int]]
) -> tuple[float, int]:
    ncon = int(data.ncon)
    if ncon <= 0:
        return 0.0, -1

    dists = np.asarray(data.contact.dist[:ncon], dtype=np.float64)
    excludes = np.asarray(data.contact.exclude[:ncon])
    mask = (excludes == 0) & (dists < 0.0)
    if not np.any(mask):
        return 0.0, -1

    if not ignored_geom_pairs:
        index = int(np.argmin(np.where(mask, dists, 0.0)))
        return float(-dists[index]), index

    geoms = np.asarray(data.contact.geom[:ncon], dtype=np.int64)
    max_pen = 0.0
    index = -1
    for idx in np.flatnonzero(mask):
        g1 = int(geoms[idx, 0])
        g2 = int(geoms[idx, 1])
        pair = (g1, g2) if g1 <= g2 else (g2, g1)
        if pair in ignored_geom_pairs:
            continue
        pen = float(-dists[idx])
        if pen > max_pen:
            max_pen = pen
            index = int(idx)
    return max_pen, index


def dof_groups(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Free joints start with three translations, followed by three rotations."""
    joints = model.dof_jntid
    types = model.jnt_type[joints]
    offset = np.arange(model.nv) - model.jnt_dofadr[joints]
    linear = (types == mujoco.mjtJoint.mjJNT_SLIDE) | (
        (types == mujoco.mjtJoint.mjJNT_FREE) & (offset < 3)
    )
    return np.flatnonzero(~linear), np.flatnonzero(linear)


def dof_peak(data: mujoco.MjData, indices: np.ndarray) -> tuple[float, int]:
    if not indices.size:
        return 0.0, -1
    forces = np.abs(data.qfrc_actuator[indices])
    index = int(forces.argmax())
    return float(forces[index]), int(indices[index])


def compute_peak_torque(data: mujoco.MjData) -> float:
    return dof_peak(data, dof_groups(data.model)[0])[0]


def compute_peak_force(data: mujoco.MjData) -> float:
    return dof_peak(data, dof_groups(data.model)[1])[0]


def compute_control_power(data: mujoco.MjData) -> float:
    """Compute instantaneous mechanical control power sum(|qfrc_actuator * qvel|) in Watts."""
    if data.qfrc_actuator.size == 0 or data.qvel.size == 0:
        return 0.0
    return float(np.sum(np.abs(data.qfrc_actuator * data.qvel)))


def compute_attitude_tilt_deg(data: mujoco.MjData, body_id: int) -> float:
    """Compute angle (degrees) between body local +Z axis and world +Z axis."""
    if body_id <= 0:
        return 0.0
    rot = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip(rot[2, 2], -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def aggregate_episodes(episodes: list[EpisodeMetrics]) -> AggregateMetrics:
    """Aggregate per-seed EpisodeMetrics into gate-level AggregateMetrics."""
    if not episodes:
        raise ValueError("Cannot aggregate an empty list of episodes.")

    n = len(episodes)
    return AggregateMetrics(
        success_rate=sum(1.0 for e in episodes if e.success) / n,
        task_duration_s=sum(e.task_duration_s for e in episodes) / n,
        max_penetration_m=max(e.max_penetration_m for e in episodes),
        peak_joint_torque_nm=max(e.peak_joint_torque_nm for e in episodes),
        peak_joint_force_n=max(e.peak_joint_force_n for e in episodes),
        custom={name: max(e.custom[name] for e in episodes) for name in episodes[0].custom},
        control_energy_j=sum(e.control_energy_j for e in episodes) / n,
        attitude_instability_rate=sum(1.0 for e in episodes if e.attitude_unstable) / n,
        diverged_count=sum(1 for e in episodes if e.diverged),
    )
