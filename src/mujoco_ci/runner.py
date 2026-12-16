"""Deterministic headless MuJoCo batch runner with divergence guard and trajectory capture."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mujoco_ci.config import ConfigError, MetricRule, RunConfig, SimulationConfig, TaskConfig
from mujoco_ci.controller import load_controller, project_imports
from mujoco_ci.metrics import (
    AggregateMetrics,
    EpisodeMetrics,
    Event,
    StepTelemetry,
    aggregate_episodes,
    build_ignored_geom_pair_ids,
    compute_attitude_tilt_deg,
    compute_control_power,
    deepest_contact,
    dof_groups,
    dof_peak,
    is_state_finite,
    resolve_attitude_body_id,
)
from mujoco_ci.task import evaluator_for, metric_functions


@dataclass(frozen=True)
class TrajectoryFrame:
    """Single decimated 3D physics state snapshot for failure .rrd recording."""

    step_idx: int
    sim_time_s: float
    qpos: np.ndarray
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray


@dataclass(frozen=True)
class EpisodeTrajectory:
    """Captured 3D frames and scalar telemetry for a single seed."""

    seed: int
    frames: tuple[TrajectoryFrame, ...]
    telemetry: tuple[StepTelemetry, ...]


@dataclass(frozen=True)
class BatchRunResult:
    """Complete result for running one controller across all configured seeds."""

    episodes: tuple[EpisodeMetrics, ...]
    aggregate: AggregateMetrics
    trajectories: dict[int, EpisodeTrajectory]
    model: mujoco.MjModel | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


def _reset_with_seed(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    seed: int,
    sim_cfg: SimulationConfig,
) -> None:
    mujoco.mj_resetData(model, data)
    rng = np.random.default_rng(seed)

    if sim_cfg.reset_noise_qpos > 0.0 and model.njnt > 0:
        for j in range(model.njnt):
            jtype = int(model.jnt_type[j])
            qadr = int(model.jnt_qposadr[j])
            if jtype in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                val = float(data.qpos[qadr]) + float(
                    rng.uniform(-sim_cfg.reset_noise_qpos, sim_cfg.reset_noise_qpos)
                )
                if model.jnt_limited[j]:
                    low = float(model.jnt_range[j, 0])
                    high = float(model.jnt_range[j, 1])
                    val = float(np.clip(val, low, high))
                data.qpos[qadr] = val
            elif jtype == mujoco.mjtJoint.mjJNT_FREE:
                # Perturb xyz translation only; keep unit quaternion valid.
                data.qpos[qadr : qadr + 3] += rng.uniform(
                    -sim_cfg.reset_noise_qpos,
                    sim_cfg.reset_noise_qpos,
                    size=3,
                )

    if sim_cfg.reset_noise_qvel > 0.0 and model.nv > 0:
        data.qvel[:] += rng.uniform(-sim_cfg.reset_noise_qvel, sim_cfg.reset_noise_qvel, model.nv)

    mujoco.mj_forward(model, data)


def _capture_frame(data: mujoco.MjData, step_idx: int) -> TrajectoryFrame:
    return TrajectoryFrame(
        step_idx=step_idx,
        sim_time_s=float(data.time),
        qpos=np.array(data.qpos, dtype=np.float64, copy=True),
        geom_xpos=np.array(data.geom_xpos, dtype=np.float64, copy=True),
        geom_xmat=np.array(data.geom_xmat, dtype=np.float64, copy=True),
    )


_BAD_WARNINGS = tuple(
    getattr(mujoco.mjtWarning, "mjWARN_" + name)
    for name in ("BADQPOS", "BADQVEL", "BADQACC", "BADCTRL")
)


def _bad_state(data: mujoco.MjData) -> str | None:
    for code in _BAD_WARNINGS:
        warning = data.warning[code]
        if warning.number:
            return f"{code.name} at index {warning.lastinfo}"
    if not is_state_finite(data) or not np.all(np.isfinite(data.qacc)):
        for key in ("qpos", "qvel", "qfrc_actuator", "ctrl", "qacc"):
            bad = np.flatnonzero(~np.isfinite(getattr(data, key)))
            if len(bad):
                return f"nonfinite {key}[{bad[0]}]"
    return None


class _Trace:
    """Decimate regular frames but always retain event frames, including short spikes."""

    def __init__(self, dt: float, fps: int):
        self.frames: dict[int, TrajectoryFrame] = {}
        self.samples: dict[int, StepTelemetry] = {}
        self.important: dict[str, tuple[TrajectoryFrame, StepTelemetry]] = {}
        self.last: tuple[TrajectoryFrame, StepTelemetry] | None = None
        self.frame_stride = max(1, round(1 / (dt * fps)))
        self.sample_stride = max(1, round(1 / (dt * min(50, 2 * fps))))

    def add(self, data, sample, events, final=False):
        step = sample.step_idx
        # Retain just one rolling frame in case the next step auto-resets.
        frame = _capture_frame(data, step)
        self.last = frame, sample
        if final or step % self.frame_stride == 0:
            self.frames[step] = frame
        if final or step <= 1 or step % self.sample_stride == 0:
            self.samples[step] = sample
        for key in events:
            self.important[key] = (frame, sample)

    def finish(self, seed):
        if self.last:
            self.important["last_valid"] = self.last
        for frame, sample in self.important.values():
            self.frames[frame.step_idx] = frame
            self.samples[sample.step_idx] = sample
        return EpisodeTrajectory(
            seed,
            tuple(self.frames[i] for i in sorted(self.frames)),
            tuple(self.samples[i] for i in sorted(self.samples)),
        )


def _joint_name(model, index):
    jid = int(model.dof_jntid[index])
    return model.joint(jid).name or f"joint_{jid}"


def _contact_name(model, data, index):
    return " ↔ ".join(
        (model.geom(int(g)).name or f"geom_{g}") if g >= 0 else "flex"
        for g in data.contact.geom[index]
    )


def _custom_values(functions, model, data, step):
    values = {}
    for name, (fn, _) in functions.items():
        val = float(fn(model, data, step))
        if not math.isfinite(val) or val < 0:
            raise ConfigError(f"Metric {name} must return a finite non-negative cost.")
        values[name] = val
    return values


def _crossed(rule: MetricRule | None, value: float, base: float | None) -> bool:
    if not rule:
        return False
    if rule.max_abs is not None and value > rule.max_abs + 1e-12:
        return True
    if base is None:
        return False
    return (rule.max_delta is not None and value > base + rule.max_delta + 1e-12) or (
        rule.max_ratio is not None and base > 0 and value > base * rule.max_ratio + 1e-12
    )


class _Stats:
    def __init__(self, model, body, ignored, functions, rules, baseline, tilt_limit):
        self.model, self.body, self.ignored = model, body, ignored
        self.rot, self.lin = dof_groups(model)
        self.functions, self.rules, self.baseline = functions, rules, baseline
        self.tilt_limit = tilt_limit
        self.events: dict[str, Event] = {}
        self.peaks = {
            "max_penetration_m": 0.0,
            "peak_joint_torque_nm": 0.0,
            "peak_joint_force_n": 0.0,
            "peak_tilt_deg": 0.0,
            "control_power_w": 0.0,
        }
        self.custom = dict.fromkeys(functions, 0.0)
        self.energy = 0.0
        self.unstable_steps = 0

    def observe(self, data, step, power, *, at_reset=False, start_effort=None):
        """Sample the synchronized terminal state and both ends of the held control."""
        model = self.model
        pen, ci = deepest_contact(data, self.ignored)
        # The reset control is never applied when a policy supplies a first action.
        torque, ti = (0.0, -1) if at_reset else dof_peak(data, self.rot)
        force, fi = (0.0, -1) if at_reset else dof_peak(data, self.lin)
        if start_effort:
            (t0, tid), (f0, fid) = start_effort
            if t0 > torque:
                torque, ti = t0, tid
            if f0 > force:
                force, fi = f0, fid
        tilt = compute_attitude_tilt_deg(data, self.body)
        custom = {} if at_reset else _custom_values(self.functions, model, data, step - 1)
        sample = StepTelemetry(step, float(data.time), pen, torque, power, tilt, force, custom)
        changed = []

        def mark(key, source=""):
            self.events[key] = Event(step, float(data.time), source)
            changed.append(key)

        if tilt > self.tilt_limit:
            self.unstable_steps += int(not at_reset)
            if "attitude_instability_rate" not in self.events:
                mark("attitude_instability_rate", model.body(self.body).name)

        values = {
            "max_penetration_m": pen,
            "peak_joint_torque_nm": torque,
            "peak_joint_force_n": force,
            "peak_tilt_deg": tilt,
            "control_power_w": power,
        }
        for name, value in values.items():
            if value > self.peaks[name]:
                self.peaks[name] = value
                source = ""
                if name == "max_penetration_m":
                    source = _contact_name(model, data, ci)
                elif name == "peak_joint_torque_nm":
                    source = _joint_name(model, ti)
                elif name == "peak_joint_force_n":
                    source = _joint_name(model, fi)
                mark(name, source)
        for name, value in custom.items():
            if self.functions[name][1] == "final" or value > self.custom[name]:
                self.custom[name] = value
                mark(name)
        if not at_reset:
            values.update(custom)
            values.update(control_energy_j=self.energy, task_duration_s=float(data.time))
        for name, value in values.items():
            key = f"first_exceeded.{name}"
            if name not in self.rules or key in self.events:
                continue
            if name in self.functions and self.functions[name][1] == "final":
                continue
            base = self.baseline.get_metric(name) if self.baseline else None
            if _crossed(self.rules.get(name), value, base):
                mark(key, self.events[name].source if name in self.events else "")
        return sample, changed


def run_episode(
    model: mujoco.MjModel,
    controller: Any,
    seed: int,
    sim_cfg: SimulationConfig,
    attitude_body_id: int,
    ignored_geom_pairs: frozenset[tuple[int, int]],
    *,
    capture_trajectory: bool = False,
    record_fps: int = 25,
    task: TaskConfig | None = None,
    evaluator: Any = None,
    functions: dict[str, tuple[Callable, str]] | None = None,
    rules: dict[str, MetricRule] | None = None,
    baseline: AggregateMetrics | None = None,
) -> tuple[EpisodeMetrics, EpisodeTrajectory | None]:
    task = task or TaskConfig()
    if task.evaluator == "auto":
        from mujoco_ci.benchmarks import DegradedController, HealthyController

        if isinstance(controller, (HealthyController, DegradedController)):
            task = TaskConfig("builtin:balance_bot")
            evaluator = evaluator_for(task, Path.cwd())
    data = mujoco.MjData(model)
    _reset_with_seed(model, data, seed, sim_cfg)
    if callable(getattr(controller, "reset", None)):
        controller.reset(model, data, seed)
    if callable(getattr(evaluator, "reset", None)):
        evaluator.reset(model, data, seed)
    reason = _bad_state(data)
    if not reason:
        mujoco.mj_forward(model, data)
        reason = _bad_state(data)
    dt = float(model.opt.timestep)
    trace = _Trace(dt, record_fps) if capture_trajectory else None
    stats = _Stats(
        model,
        attitude_body_id,
        ignored_geom_pairs,
        functions or {},
        rules or {},
        baseline,
        sim_cfg.attitude_max_tilt_deg,
    )
    legacy = getattr(controller, "is_success", None) if task.evaluator == "auto" else None
    source = (
        task.evaluator
        if evaluator is not None
        else ("controller" if callable(legacy) else "stability")
    )
    judge = getattr(evaluator, "is_success", evaluator)
    stop = getattr(controller, "is_terminated", None)
    taken = 0
    success = False
    if not reason:
        sample, changed = stats.observe(data, 0, 0.0, at_reset=True)
        if trace:
            trace.add(data, sample, changed)

    attempted = 0
    for i in range(sim_cfg.max_steps):
        if reason:
            break
        attempted = i + 1
        if i % sim_cfg.control_decimation == 0:
            action = controller.step(model, data, i)
            if action is not None:
                arr = np.asarray(action, dtype=np.float64).reshape(-1)
                if arr.size != model.nu:
                    raise ConfigError(
                        f"Controller returned {arr.size} controls, expected {model.nu}."
                    )
                data.ctrl[:] = arr
        reason = _bad_state(data)
        if reason:
            break

        # Apply the new command at the start of this interval. No second control callback.
        mujoco.mj_fwdActuation(model, data)
        start_power = compute_control_power(data)
        efforts = dof_peak(data, stats.rot), dof_peak(data, stats.lin)
        reason = _bad_state(data)
        if reason:
            break
        mujoco.mj_step(model, data)
        taken += 1
        reason = _bad_state(data)
        if reason:
            break

        # mj_step ends with integration. Refresh only dependent stages (also for RK4).
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_fwdActuation(model, data)
        reason = _bad_state(data)
        if reason:
            break
        power = 0.5 * (start_power + compute_control_power(data))
        stats.energy += power * dt
        if not math.isfinite(stats.energy):
            reason = "nonfinite mechanical work"
            stats.energy = 0.0
            break
        sample, changed = stats.observe(data, taken, power, start_effort=efforts)
        # An independent success predicate defines completion. Legacy hooks must
        # hold at termination, never latch a success observed earlier.
        reached = bool(judge(model, data, i)) if judge is not None else False
        current = bool(legacy(model, data, i)) if callable(legacy) else reached
        terminated = bool(stop(model, data, i)) if callable(stop) else False
        final = reached or terminated or taken == sim_cfg.max_steps
        reason = _bad_state(data)
        if reason:
            break
        if trace:
            trace.add(data, sample, changed, final)
        if final:
            success = (
                current
                if source != "stability"
                else (
                    taken == sim_cfg.max_steps and "attitude_instability_rate" not in stats.events
                )
            )
            break

    if reason:
        success = False
        stats.events["diverged"] = Event(attempted, taken * dt, reason)
    duration = float(data.time) if success else sim_cfg.max_steps * dt
    end_reason = reason or (
        "success" if success else ("timeout" if taken == sim_cfg.max_steps else "early_stop")
    )
    ep = EpisodeMetrics(
        seed=seed,
        success=success,
        diverged=bool(reason),
        task_duration_s=duration,
        max_penetration_m=stats.peaks["max_penetration_m"],
        peak_joint_torque_nm=stats.peaks["peak_joint_torque_nm"],
        peak_joint_force_n=stats.peaks["peak_joint_force_n"],
        control_energy_j=stats.energy,
        attitude_unstable=bool(reason) or "attitude_instability_rate" in stats.events,
        peak_tilt_deg=stats.peaks["peak_tilt_deg"],
        unstable_step_ratio=stats.unstable_steps / taken if taken else float(bool(reason)),
        steps_taken=taken,
        termination_reason=end_reason,
        success_source=source,
        events=stats.events,
        custom=stats.custom,
    )
    return ep, trace.finish(seed) if trace else None


def load_model(mjcf_path: Path) -> mujoco.MjModel:
    """Load an MJCF model from disk without touching any OpenGL/rendering subsystem."""
    try:
        return mujoco.MjModel.from_xml_path(str(mjcf_path))
    except Exception as exc:
        raise ConfigError(f"Failed to load MJCF model '{mjcf_path}': {exc}") from exc


def run_batch(
    model: mujoco.MjModel,
    config: RunConfig,
    controller_spec: str | None,
    controller_params: dict[str, Any],
    *,
    capture_trajectories: bool = False,
    baseline: AggregateMetrics | None = None,
) -> BatchRunResult:
    """Run all configured seeds for one controller entrypoint."""
    with project_imports(config.config_dir):
        return _run_batch(
            model, config, controller_spec, controller_params, capture_trajectories, baseline
        )


def _run_batch(model, config, controller_spec, controller_params, capture_trajectories, baseline):
    controller = load_controller(controller_spec, controller_params, base_dir=config.config_dir)
    functions = metric_functions(config.metrics, config.config_dir)
    try:
        attitude_body_id = (
            resolve_attitude_body_id(model, config.scene.attitude_body)
            if config.scene.monitor_attitude
            else 0
        )
        ignored_pairs = build_ignored_geom_pair_ids(model, config.scene.ignore_geom_pairs)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    episodes: list[EpisodeMetrics] = []
    trajectories: dict[int, EpisodeTrajectory] = {}

    for seed in config.simulation.seeds:
        ep, traj = run_episode(
            model=model,
            controller=controller,
            seed=seed,
            sim_cfg=config.simulation,
            attitude_body_id=attitude_body_id,
            ignored_geom_pairs=ignored_pairs,
            capture_trajectory=capture_trajectories,
            record_fps=config.recording.fps,
            task=config.task,
            evaluator=evaluator_for(config.task, config.config_dir),
            functions=functions,
            rules=config.gate.rules,
            baseline=baseline,
        )
        episodes.append(ep)
        if traj is not None:
            trajectories[seed] = traj

    return BatchRunResult(
        episodes=tuple(episodes),
        aggregate=aggregate_episodes(episodes),
        trajectories=trajectories,
        model=model,
    )
