"""End-to-end CLI tests covering pass (exit 0), regression fail (exit 1), and error (exit 2)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from mujoco_ci.cli import main
from mujoco_ci.gate import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_PASS
from mujoco_ci.report import PR_COMMENT_MARKER


def _find_rerun_cli() -> str:
    candidate = Path(sys.executable).parent / "rerun"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("rerun")
    assert found is not None
    return found


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _base_config(candidate_ctrl: str, mode: str = "dual_entrypoint") -> dict:
    return {
        "schema_version": 1,
        "name": "e2e-balance-bot",
        "mode": mode,
        "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
        "simulation": {"seeds": [0, 1, 2], "max_steps": 300},
        "baseline": {
            "controller": "mujoco_ci.benchmarks.controllers:HealthyController",
            "params": {},
        },
        "candidate": {"controller": candidate_ctrl, "params": {}},
        "gate": {
            "success_rate": {"min_abs": 0.80, "max_drop": 0.05},
            "task_duration_s": {"max_abs": 3.0, "max_delta": 0.30},
            "max_penetration_m": {"max_abs": 0.020, "max_delta": 0.005},
            "peak_joint_torque_nm": {"max_abs": 50.0, "max_ratio": 1.20},
            "control_energy_j": {"max_abs": 150.0, "max_ratio": 1.25},
            "attitude_instability_rate": {"max_abs": 0.20, "max_delta": 0.05},
        },
        "recording": {
            "enabled": True,
            "output_dir": "artifacts/rrd",
            "fps": 25,
            "max_failed_rrds": 2,
            "prefer_mjcf_tree": True,
        },
        "report": {
            "markdown_path": "artifacts/report.md",
            "json_path": "artifacts/summary.json",
        },
    }


def test_e2e_healthy_candidate_passes_with_zero_rrds(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "mujoco-ci.yaml",
        _base_config("mujoco_ci.benchmarks.controllers:HealthyController"),
    )
    out_dir = tmp_path / "out"

    rc = main(["run", "--config", str(cfg_path), "--output-dir", str(out_dir)])
    assert rc == EXIT_PASS

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert report_md.startswith(PR_COMMENT_MARKER)
    assert "✅ MuJoCo CI Regression Gate: PASSED" in report_md
    assert "❌" not in report_md
    assert summary["passed"] is True
    assert summary["exit_code"] == 0
    assert summary["failed_seeds"] == []
    assert summary["artifacts"]["rrd_files"] == []

    # Passing run MUST NOT emit any .rrd files
    rrd_dir = out_dir / "rrd"
    assert not rrd_dir.exists() or list(rrd_dir.glob("*.rrd")) == []


def test_e2e_degraded_candidate_fails_and_writes_verified_rrds(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "mujoco-ci.yaml",
        _base_config("mujoco_ci.benchmarks.controllers:DegradedController"),
    )
    out_dir = tmp_path / "out"

    rc = main(["run", "--config", str(cfg_path), "--output-dir", str(out_dir)])
    assert rc == EXIT_GATE_FAIL

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert report_md.startswith(PR_COMMENT_MARKER)
    assert "❌ MuJoCo CI Regression Gate: FAILED" in report_md
    assert summary["passed"] is False
    assert summary["exit_code"] == 1
    assert set(summary["failed_seeds"]) == {0, 1, 2}

    failed_metrics = {c["metric"] for c in summary["gate_checks"] if not c["passed"]}
    assert {
        "success_rate",
        "task_duration_s",
        "max_penetration_m",
        "peak_joint_torque_nm",
        "control_energy_j",
        "attitude_instability_rate",
    }.issubset(failed_metrics)

    # max_failed_rrds=2 caps generated .rrd count to 2
    rrd_paths = [Path(p) for p in summary["artifacts"]["rrd_files"]]
    assert len(rrd_paths) == 2

    rerun_cli = _find_rerun_cli()
    for rrd_path in rrd_paths:
        assert rrd_path.is_file()
        assert rrd_path.stat().st_size > 10_000
        verify = subprocess.run(
            [rerun_cli, "rrd", "verify", str(rrd_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert verify.returncode == 0, f"{rrd_path} failed verify: {verify.stderr}"


def test_e2e_mode_b_save_and_compare_baseline_json(tmp_path: Path) -> None:
    snap_path = tmp_path / "baseline_snapshot.json"

    # Step 1: Save healthy baseline snapshot
    save_cfg = _write_yaml(
        tmp_path / "save.yaml",
        _base_config("mujoco_ci.benchmarks.controllers:HealthyController", mode="baseline_json"),
    )
    rc_save = main(
        [
            "run",
            "--config",
            str(save_cfg),
            "--save-baseline",
            str(snap_path),
            "--output-dir",
            str(tmp_path / "out_save"),
        ]
    )
    assert rc_save == EXIT_PASS
    assert snap_path.is_file()

    # Step 2: Compare degraded candidate against saved baseline JSON
    fail_cfg = _write_yaml(
        tmp_path / "fail.yaml",
        _base_config("mujoco_ci.benchmarks.controllers:DegradedController", mode="baseline_json"),
    )
    out_fail = tmp_path / "out_fail"
    rc_fail = main(
        [
            "run",
            "--config",
            str(fail_cfg),
            "--baseline-json",
            str(snap_path),
            "--output-dir",
            str(out_fail),
        ]
    )
    assert rc_fail == EXIT_GATE_FAIL
    rrd_files = list((out_fail / "rrd").glob("*.rrd"))
    assert len(rrd_files) == 2


def test_e2e_file_path_callable_controller(tmp_path: Path) -> None:
    script = tmp_path / "custom_policy.py"
    script.write_text(
        "import numpy as np\n"
        "def hold_upright(model, data, step_idx):\n"
        "    return np.zeros(model.nu, dtype=np.float64)\n",
        encoding="utf-8",
    )
    cfg = _base_config("custom_policy.py:hold_upright")
    cfg["simulation"] = {
        "seeds": [0],
        "max_steps": 60,
        "reset_noise_qpos": 0.0,
        "reset_noise_qvel": 0.0,
    }
    cfg["baseline"] = {"controller": None, "params": {}}
    cfg["gate"] = {"success_rate": {"min_abs": 1.0}}
    cfg_path = _write_yaml(tmp_path / "fn.yaml", cfg)

    rc = main(["run", "--config", str(cfg_path), "--output-dir", str(tmp_path / "out_fn")])
    assert rc == EXIT_PASS


def test_e2e_invalid_config_exits_with_code_2(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("schema_version: 99\n", encoding="utf-8")

    rc = main(["run", "--config", str(bad_cfg)])
    assert rc == EXIT_ERROR

    rc_missing = main(["run", "--config", str(tmp_path / "nonexistent.yaml")])
    assert rc_missing == EXIT_ERROR
