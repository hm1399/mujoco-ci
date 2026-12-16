"""Unit tests for the 6 hard physics metrics and NaN/Inf divergence guard."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from mujoco_ci.benchmarks import BALANCE_BOT_XML, DegradedController
from mujoco_ci.config import SimulationConfig
from mujoco_ci.metrics import (
    build_ignored_geom_pair_ids,
    compute_attitude_tilt_deg,
    compute_control_power,
    compute_peak_force,
    compute_peak_torque,
    compute_step_penetration,
    resolve_attitude_body_id,
)
from mujoco_ci.runner import load_model, run_episode


def test_peak_torque_reads_qfrc_actuator_not_raw_ctrl() -> None:
    model = load_model(BALANCE_BOT_XML)
    data = mujoco.MjData(model)
    # slide_motor has gear=20; ctrl=1.5 must yield qfrc_actuator=30.0 (not 1.5)
    data.ctrl[0] = 1.5
    data.ctrl[1] = -0.5
    mujoco.mj_forward(model, data)

    peak = compute_peak_force(data)
    assert math.isclose(compute_peak_torque(data), 5.0, rel_tol=1e-6)
    assert math.isclose(peak, 30.0, rel_tol=1e-6)
    assert peak > float(np.max(np.abs(data.ctrl))) * 10.0


def test_penetration_filters_active_contacts_and_ignored_pairs() -> None:
    model = load_model(BALANCE_BOT_XML)
    data = mujoco.MjData(model)

    # Press cart gently into the floor so a real active contact with dist < 0 forms
    jid_z = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cart_z")
    data.qpos[model.jnt_qposadr[jid_z]] = -0.012
    mujoco.mj_forward(model, data)

    assert data.ncon > 0
    raw_pen = compute_step_penetration(data)
    assert raw_pen > 0.005

    # Ignoring the ("floor", "cart_geom") pair must filter out that penetration
    ignored = build_ignored_geom_pair_ids(model, (("floor", "cart_geom"),))
    filtered_pen = compute_step_penetration(data, ignored_geom_pairs=ignored)
    assert filtered_pen == 0.0

    # Marking contact as excluded must also ignore it
    data.contact.exclude[: data.ncon] = 1
    assert compute_step_penetration(data) == 0.0


def test_control_power_and_energy_formula() -> None:
    model = load_model(BALANCE_BOT_XML)
    data = mujoco.MjData(model)
    data.ctrl[0] = 1.0  # gear=20 -> qfrc_actuator[0] = 20.0
    data.ctrl[1] = -0.5  # gear=10 -> qfrc_actuator[2] = -5.0
    data.qvel[0] = 2.0
    data.qvel[2] = -3.0
    mujoco.mj_forward(model, data)

    # Expected power: |20 * 2| + |-5 * -3| = 40 + 15 = 55 W
    power = compute_control_power(data)
    assert math.isclose(power, 55.0, rel_tol=1e-6)


def test_attitude_tilt_angle_formula() -> None:
    model = load_model(BALANCE_BOT_XML)
    data = mujoco.MjData(model)
    pole_id = resolve_attitude_body_id(model, "pole")
    jid_pole = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pole_hinge")

    # Upright: 0 degrees
    data.qpos[model.jnt_qposadr[jid_pole]] = 0.0
    mujoco.mj_forward(model, data)
    assert math.isclose(compute_attitude_tilt_deg(data, pole_id), 0.0, abs_tol=1e-6)

    # Tilted 45 degrees (pi / 4 rad)
    data.qpos[model.jnt_qposadr[jid_pole]] = math.pi / 4.0
    mujoco.mj_forward(model, data)
    assert math.isclose(compute_attitude_tilt_deg(data, pole_id), 45.0, abs_tol=1e-4)


def test_nan_control_triggers_unconditional_divergence() -> None:
    model = load_model(BALANCE_BOT_XML)
    pole_id = resolve_attitude_body_id(model, "pole")
    sim_cfg = SimulationConfig(seeds=(0,), max_steps=100)
    ctrl = DegradedController(mode="diverge")

    ep, _ = run_episode(
        model=model,
        controller=ctrl,
        seed=0,
        sim_cfg=sim_cfg,
        attitude_body_id=pole_id,
        ignored_geom_pairs=frozenset(),
    )
    assert ep.diverged is True
    assert ep.success is False
    assert ep.attitude_unstable is True
    assert math.isclose(ep.task_duration_s, 100 * model.opt.timestep, rel_tol=1e-6)
