"""Tests for fixed-seed determinism and pure MJCF zero-input regression mode."""

from __future__ import annotations

from pathlib import Path

from mujoco_ci.config import parse_config_dict
from mujoco_ci.runner import load_model, run_batch


def test_fixed_seed_runs_are_bitwise_deterministic(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "determinism-check",
            "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
            "simulation": {"seeds": [0, 7, 42], "max_steps": 250},
            "baseline": {"controller": "mujoco_ci.benchmarks.controllers:HealthyController"},
            "candidate": {"controller": "mujoco_ci.benchmarks.controllers:HealthyController"},
        },
        config_dir=tmp_path,
    )
    model = load_model(cfg.resolve_mjcf_path())

    run_a = run_batch(model, cfg, cfg.candidate.controller, cfg.candidate.params)
    run_b = run_batch(model, cfg, cfg.candidate.controller, cfg.candidate.params)

    assert run_a.aggregate == run_b.aggregate
    assert run_a.episodes == run_b.episodes


def test_pure_mjcf_zero_input_mode_runs_cleanly(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "zero-input-mjcf",
            "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
            "simulation": {
                "seeds": [0, 1],
                "max_steps": 100,
                "reset_noise_qpos": 0.0,
                "reset_noise_qvel": 0.0,
            },
            "baseline": {"controller": None},
            "candidate": {"controller": None},
        },
        config_dir=tmp_path,
    )
    model = load_model(cfg.resolve_mjcf_path())
    batch = run_batch(model, cfg, None, {})

    assert len(batch.episodes) == 2
    assert batch.aggregate.diverged_count == 0
    assert batch.aggregate.peak_joint_torque_nm == 0.0
    assert batch.aggregate.control_energy_j == 0.0
    # Zero initial tilt + zero control keeps upright pole stable -> default success=True
    assert batch.aggregate.success_rate == 1.0
