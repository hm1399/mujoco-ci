"""Tests for mujoco-ci.yaml parsing, defaults, validation, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from mujoco_ci.config import ConfigError, load_config, parse_config_dict


def test_parse_minimal_valid_config(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "minimal-check",
            "scene": {"mjcf": "builtin:balance_bot"},
        },
        config_dir=tmp_path,
    )
    assert cfg.schema_version == 1
    assert cfg.name == "minimal-check"
    assert cfg.mode == "dual_entrypoint"
    assert cfg.simulation.seeds == (0, 1, 2, 3, 4)
    assert cfg.simulation.max_steps == 300
    assert cfg.baseline.controller is None
    assert cfg.baseline.controller_specified is False
    assert cfg.candidate.controller is None
    assert cfg.candidate.controller_specified is False
    assert cfg.config_hash.startswith("sha256:")
    assert cfg.resolve_mjcf_path().is_file()


def test_load_example_config_from_disk() -> None:
    example_path = Path(__file__).resolve().parents[1] / "examples" / "mujoco-ci.yaml"
    cfg = load_config(example_path)
    assert cfg.name == "balance-bot-regression"
    assert cfg.scene.attitude_body == "pole"
    assert cfg.gate.rules["success_rate"].min_abs == 0.80
    assert cfg.gate.rules["max_penetration_m"].max_delta == 0.005


def test_missing_scene_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="scene"):
        parse_config_dict({"schema_version": 1, "name": "no-scene"}, config_dir=tmp_path)


def test_unknown_root_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config_dict(
            {
                "schema_version": 1,
                "scene": {"mjcf": "builtin:balance_bot"},
                "bogus_section": {},
            },
            config_dir=tmp_path,
        )


def test_invalid_mode_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Invalid 'mode'"):
        parse_config_dict(
            {
                "schema_version": 1,
                "mode": "unsupported_mode",
                "scene": {"mjcf": "builtin:balance_bot"},
            },
            config_dir=tmp_path,
        )


def test_git_worktree_mode_and_git_ref_parsing(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "mode": "git_worktree",
            "scene": {"mjcf": "builtin:balance_bot"},
            "baseline": {"git_ref": "origin/main"},
            "candidate": {"controller": "policy.py:MyController"},
        },
        config_dir=tmp_path,
    )
    assert cfg.mode == "git_worktree"
    assert cfg.baseline.git_ref == "origin/main"
    assert cfg.baseline.controller is None
    assert cfg.baseline.controller_specified is False
    assert cfg.candidate.controller == "policy.py:MyController"
    assert cfg.candidate.controller_specified is True

    cfg_explicit_null = parse_config_dict(
        {
            "schema_version": 1,
            "mode": "git_worktree",
            "scene": {"mjcf": "builtin:balance_bot"},
            "baseline": {"git_ref": "HEAD~1", "controller": None},
            "candidate": {"controller": "policy.py:MyController"},
        },
        config_dir=tmp_path,
    )
    assert cfg_explicit_null.baseline.controller is None
    assert cfg_explicit_null.baseline.controller_specified is True

    with pytest.raises(ConfigError, match="git_ref"):
        parse_config_dict(
            {
                "schema_version": 1,
                "mode": "git_worktree",
                "scene": {"mjcf": "builtin:balance_bot"},
                "baseline": {"git_ref": "   "},
            },
            config_dir=tmp_path,
        )


def test_gate_rule_direction_validation(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="higher-is-better"):
        parse_config_dict(
            {
                "schema_version": 1,
                "scene": {"mjcf": "builtin:balance_bot"},
                "gate": {"success_rate": {"max_abs": 0.5}},
            },
            config_dir=tmp_path,
        )

    with pytest.raises(ConfigError, match="lower-is-better"):
        parse_config_dict(
            {
                "schema_version": 1,
                "scene": {"mjcf": "builtin:balance_bot"},
                "gate": {"max_penetration_m": {"min_abs": 0.01}},
            },
            config_dir=tmp_path,
        )


def test_duplicate_seeds_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="duplicate"):
        parse_config_dict(
            {
                "schema_version": 1,
                "scene": {"mjcf": "builtin:balance_bot"},
                "simulation": {"seeds": [0, 1, 1]},
            },
            config_dir=tmp_path,
        )
