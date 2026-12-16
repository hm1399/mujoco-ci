"""Physical boundary cases that can look successful to a simulation smoke test."""

from __future__ import annotations

import math

import mujoco
import pytest

from mujoco_ci.config import MetricRule, SimulationConfig
from mujoco_ci.metrics import compute_peak_force, compute_peak_torque
from mujoco_ci.runner import run_episode


def rail(joint="slide", gear=1.0):
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
    <option timestep=".01" gravity="0 0 0"/>
    <worldbody><body name="link"><joint name="axis" type="{joint}" axis="1 0 0"/>
    <geom type="sphere" size=".3" mass="1"/></body></worldbody>
    <actuator><motor joint="axis" gear="{gear}"/></actuator></mujoco>""")


class Passive:
    def reset(self, model, data, seed):
        self.data = data

    def step(self, model, data, step_idx):
        return None


def episode(model, policy, n=5, **kwargs):
    sim = SimulationConfig(
        max_steps=n, reset_noise_qpos=0, reset_noise_qvel=0, attitude_max_tilt_deg=5.0
    )
    return run_episode(model, policy, 0, sim, 1, frozenset(), capture_trajectory=True, **kwargs)


def test_early_stop_is_not_a_task_and_transient_success_is_not_terminal():
    class Stop(Passive):
        def is_terminated(self, m, d, i):
            return i == 0

    class Transient(Passive):
        def is_success(self, m, d, i):
            return i == 0

    for controller in (Stop(), Transient()):
        ep, _ = episode(rail(), controller)
        assert not ep.success and ep.task_duration_s == pytest.approx(0.05)


@pytest.mark.parametrize("key", ["qpos", "qvel", "qfrc_actuator", "ctrl"])
def test_bad_state_before_step(monkeypatch, tmp_path, key):
    monkeypatch.chdir(tmp_path)

    class Bad(Passive):
        def step(self, m, d, i):
            if i == 1:
                getattr(d, key)[0] = math.nan

    ep, _ = episode(rail(), Bad())
    assert ep.diverged and not ep.success
    assert ep.events["diverged"].step == 2
    assert key in ep.termination_reason


def test_autoreset_is_a_failure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    class Overload(Passive):
        def step(self, m, d, i):
            return [1.0]

    ep, _ = episode(rail(gear=1e11), Overload())
    assert ep.diverged and "BADQACC" in ep.termination_reason


@pytest.mark.parametrize("integrator", ["Euler", "RK4"])
def test_last_frame_and_tilt_are_in_sync(integrator):
    model = rail("hinge")
    model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + integrator.upper())

    class Rotate(Passive):
        def reset(self, m, d, seed):
            d.qvel[0] = 10

    ep, traj = episode(model, Rotate(), 1)
    assert ep.peak_tilt_deg == pytest.approx(math.degrees(0.1))
    assert ep.attitude_unstable and not ep.success
    assert traj.frames[-1].geom_xmat[0, 8] == pytest.approx(math.cos(0.1))
    assert traj.frames[-1].qpos[0] == pytest.approx(0.1)


def test_last_step_contact_is_included():
    model = mujoco.MjModel.from_xml_string("""<mujoco>
    <option timestep=".1" gravity="0 0 0"/>
    <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
    <body pos="0 0 .15"><joint type="slide" axis="0 0 1"/>
    <geom name="ball" type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>""")

    class Fall(Passive):
        def reset(self, m, d, seed):
            d.qvel[0] = -1

    ep, traj = episode(model, Fall(), 1)
    assert ep.max_penetration_m == pytest.approx(0.05)
    event = ep.events["max_penetration_m"]
    assert "floor" in event.source and "ball" in event.source
    assert event.time_s == pytest.approx(0.1)
    assert traj.frames[-1].geom_xpos[1, 2] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "joint,key,field",
    [
        ("slide", "peak_joint_force_n", "peak_force_n"),
        ("hinge", "peak_joint_torque_nm", "peak_torque_nm"),
    ],
)
def test_event_preserves_a_single_step_spike(joint, key, field):
    class Pulse(Passive):
        def step(self, m, d, i):
            return [10.0 if i == 2 else 0.0]

    ep, traj = episode(rail(joint), Pulse(), rules={key: MetricRule(max_abs=5.0)})
    assert ep.events[key].step == 3
    assert ep.events["first_exceeded." + key].step == 3
    assert max(getattr(t, field) for t in traj.telemetry) == pytest.approx(10.0)
    assert 3 in {f.step_idx for f in traj.frames}
    if joint == "slide":
        assert ep.peak_joint_torque_nm == 0
        assert ep.control_energy_j == pytest.approx(0.005)
    else:
        assert ep.peak_joint_force_n == 0


def test_free_joint_dofs_and_ball_are_classified_by_unit():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
    <body><freejoint/><geom size=".1"/></body>
    <body><joint type="ball"/><geom size=".2"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(model)
    d.qfrc_actuator[:] = [10, -17, 5, 4, 1, 0, -3, 2, -6]
    assert compute_peak_force(d) == 17
    assert compute_peak_torque(d) == 6


def test_reset_ctrl_is_not_a_real_servo_peak():
    model = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/>
    <worldbody><body><joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
    <actuator><position joint="slide" kp="500"/></actuator></mujoco>""")

    class Hold(Passive):
        def reset(self, m, d, seed):
            d.qpos[0] = 0.2

        def step(self, m, d, i):
            return [0.2]

    ep, _ = episode(model, Hold())
    assert ep.peak_joint_force_n == pytest.approx(0.0)


def test_last_valid_frame_survives_invalid_command():
    class Invalid(Passive):
        def step(self, m, d, i):
            return [math.inf if i == 3 else 0.0]

    ep, traj = episode(rail(), Invalid())
    assert ep.diverged and ep.events["diverged"].step == 4
    assert traj.frames[-1].step_idx == traj.telemetry[-1].step_idx == 3
