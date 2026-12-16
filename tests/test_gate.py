"""Unit tests for regression gate threshold rules and divergence interception."""

from __future__ import annotations

from mujoco_ci.config import GateConfig, MetricRule
from mujoco_ci.gate import EXIT_GATE_FAIL, EXIT_PASS, evaluate_gate
from mujoco_ci.metrics import AggregateMetrics, EpisodeMetrics


def _make_ep(
    seed: int = 0,
    *,
    success: bool = True,
    diverged: bool = False,
    duration: float = 1.2,
    pen: float = 0.003,
    torque: float = 15.0,
    energy: float = 2.0,
    unstable: bool = False,
) -> EpisodeMetrics:
    return EpisodeMetrics(
        seed=seed,
        success=success,
        diverged=diverged,
        task_duration_s=duration,
        max_penetration_m=pen,
        peak_joint_torque_nm=torque,
        control_energy_j=energy,
        attitude_unstable=unstable,
        peak_tilt_deg=45.0 if unstable else 5.0,
    )


def _make_agg(
    *,
    success_rate: float = 1.0,
    duration: float = 1.2,
    pen: float = 0.003,
    torque: float = 15.0,
    energy: float = 2.0,
    instability: float = 0.0,
    diverged: int = 0,
) -> AggregateMetrics:
    return AggregateMetrics(
        success_rate=success_rate,
        task_duration_s=duration,
        max_penetration_m=pen,
        peak_joint_torque_nm=torque,
        control_energy_j=energy,
        attitude_instability_rate=instability,
        diverged_count=diverged,
    )


def test_gate_passes_within_thresholds() -> None:
    gate = GateConfig(
        rules={
            "success_rate": MetricRule(min_abs=0.8, max_drop=0.05),
            "task_duration_s": MetricRule(max_abs=3.0, max_delta=0.3),
            "max_penetration_m": MetricRule(max_abs=0.02, max_delta=0.005),
            "peak_joint_torque_nm": MetricRule(max_abs=50.0, max_ratio=1.2),
            "control_energy_j": MetricRule(max_abs=150.0, max_ratio=1.25),
            "attitude_instability_rate": MetricRule(max_abs=0.2, max_delta=0.05),
        }
    )
    base_eps = [_make_ep(0), _make_ep(1)]
    cand_eps = [_make_ep(0, duration=1.3, pen=0.005), _make_ep(1, duration=1.3, pen=0.005)]

    res = evaluate_gate(
        gate,
        candidate_agg=_make_agg(duration=1.3, pen=0.005),
        candidate_episodes=cand_eps,
        baseline_agg=_make_agg(),
        baseline_episodes=base_eps,
    )
    assert res.passed is True
    assert res.exit_code == EXIT_PASS
    assert res.failed_seeds == ()


def test_gate_catches_relative_penetration_delta_and_torque_ratio() -> None:
    gate = GateConfig(
        rules={
            "max_penetration_m": MetricRule(max_abs=0.05, max_delta=0.005),
            "peak_joint_torque_nm": MetricRule(max_abs=100.0, max_ratio=1.20),
        }
    )
    base_eps = [_make_ep(0, pen=0.003, torque=15.0)]
    # Still below max_abs, but breaches max_delta (+0.009 > 0.005) and max_ratio (22/15 = 1.47x)
    cand_eps = [_make_ep(0, pen=0.012, torque=22.0)]

    res = evaluate_gate(
        gate,
        candidate_agg=_make_agg(pen=0.012, torque=22.0),
        candidate_episodes=cand_eps,
        baseline_agg=_make_agg(pen=0.003, torque=15.0),
        baseline_episodes=base_eps,
    )
    assert res.passed is False
    assert res.exit_code == EXIT_GATE_FAIL
    failed_metrics = {c.metric for c in res.checks if not c.passed}
    assert "max_penetration_m" in failed_metrics
    assert "peak_joint_torque_nm" in failed_metrics
    assert res.failed_seeds == (0,)


def test_gate_unconditionally_fails_on_divergence_even_with_empty_rules() -> None:
    gate = GateConfig(rules={})
    cand_eps = [_make_ep(0), _make_ep(1, success=False, diverged=True, unstable=True)]

    res = evaluate_gate(
        gate,
        candidate_agg=_make_agg(success_rate=0.5, instability=0.5, diverged=1),
        candidate_episodes=cand_eps,
    )
    assert res.passed is False
    assert res.exit_code == EXIT_GATE_FAIL
    assert res.diverged_seeds == (1,)
    assert 1 in res.failed_seeds
    assert any(c.metric == "diverged_count" and not c.passed for c in res.checks)


def test_zero_baseline_max_ratio_does_not_false_fail_when_delta_passes() -> None:
    gate = GateConfig(
        rules={
            "max_penetration_m": MetricRule(max_delta=0.005, max_ratio=1.20),
        }
    )
    res = evaluate_gate(
        gate,
        candidate_agg=_make_agg(pen=0.001),
        candidate_episodes=[_make_ep(0, pen=0.001)],
        baseline_agg=_make_agg(pen=0.0),
        baseline_episodes=[_make_ep(0, pen=0.0)],
    )
    assert res.passed is True
