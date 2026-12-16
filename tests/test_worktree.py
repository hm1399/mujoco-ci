"""End-to-end and unit tests for Mode C (git_worktree cross-branch/commit comparison)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from mujoco_ci.benchmarks.controllers import BALANCE_BOT_XML
from mujoco_ci.cli import main
from mujoco_ci.config import ConfigError, parse_config_dict
from mujoco_ci.gate import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_PASS
from mujoco_ci.report import PR_COMMENT_MARKER
from mujoco_ci.worktree import (
    _resolve_baseline_controller_and_params,
    resolve_git_commit,
    resolve_git_repo_root,
)

HEALTHY_POLICY_CODE = """\
from mujoco_ci.benchmarks.controllers import HealthyController


class MyController(HealthyController):
    pass
"""

DEGRADED_POLICY_CODE = """\
from mujoco_ci.benchmarks.controllers import DegradedController


class MyController(DegradedController):
    pass
"""


def _find_rerun_cli() -> str:
    candidate = Path(sys.executable).parent / "rerun"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("rerun")
    assert found is not None
    return found


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "mujoco-ci-test")
    _git(repo, "config", "user.email", "test@mujoco-ci.local")
    return repo


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _worktree_count(repo: Path) -> int:
    output = _git(repo, "worktree", "list", "--porcelain")
    return sum(1 for line in output.splitlines() if line.startswith("worktree "))


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _worktree_config_dict(
    *,
    mjcf: str = "builtin:balance_bot",
    controller: str | None = "policy.py:MyController",
    mode: str = "dual_entrypoint",
    git_ref: str | None = None,
) -> dict:
    baseline_section: dict = {}
    if git_ref is not None:
        baseline_section["git_ref"] = git_ref
    return {
        "schema_version": 1,
        "name": "worktree-balance-bot",
        "mode": mode,
        "scene": {"mjcf": mjcf, "attitude_body": "pole"},
        "simulation": {"seeds": [0, 1, 2], "max_steps": 300},
        "baseline": baseline_section,
        "candidate": {"controller": controller, "params": {}},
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


def test_worktree_same_path_regression_detects_degradation_and_cleans_up(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    (repo / "policy.py").write_text(HEALTHY_POLICY_CODE, encoding="utf-8")
    cfg_path = _write_yaml(repo / "mujoco-ci.yaml", _worktree_config_dict())
    _commit_all(repo, "feat: healthy baseline controller")

    # Modify the EXACT SAME file & class name in commit 2 to simulate a regressed PR
    (repo / "policy.py").write_text(DEGRADED_POLICY_CODE, encoding="utf-8")
    _commit_all(repo, "fix: regressed controller in same file")

    out_dir = tmp_path / "out_fail"
    rc = main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--baseline-ref",
            "HEAD~1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == EXIT_GATE_FAIL

    # Ensure zero leaked worktrees
    assert _worktree_count(repo) == 1

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert report_md.startswith(PR_COMMENT_MARKER)
    assert "**Mode**: `git_worktree`" in report_md
    assert summary["mode"] == "git_worktree"
    assert summary["passed"] is False
    assert summary["exit_code"] == 1
    assert summary["baseline"] is not None
    assert summary["baseline"]["aggregate"]["success_rate"] == 1.0
    assert summary["candidate"]["aggregate"]["success_rate"] == 0.0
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

    # Verify Ghost + Candidate .rrd files pass rerun rrd verify and contain baseline entities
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
        stats = subprocess.run(
            [rerun_cli, "rrd", "stats", str(rrd_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert stats.returncode == 0
        combined = stats.stdout + stats.stderr
        assert "world/baseline" in combined
        assert "world/candidate" in combined


def test_worktree_healthy_vs_healthy_passes_with_zero_rrds(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo_healthy")
    (repo / "policy.py").write_text(HEALTHY_POLICY_CODE, encoding="utf-8")
    cfg_path = _write_yaml(
        repo / "mujoco-ci.yaml",
        _worktree_config_dict(mode="git_worktree", git_ref="HEAD~1"),
    )
    _commit_all(repo, "feat: baseline healthy")

    # Harmless edit in commit 2
    (repo / "policy.py").write_text(
        HEALTHY_POLICY_CODE + "\n# harmless comment\n", encoding="utf-8"
    )
    _commit_all(repo, "docs: add comment")

    out_dir = tmp_path / "out_pass"
    rc = main(["run", "--config", str(cfg_path), "--output-dir", str(out_dir)])
    assert rc == EXIT_PASS
    assert _worktree_count(repo) == 1

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "git_worktree"
    assert summary["passed"] is True
    assert summary["failed_seeds"] == []
    assert summary["artifacts"]["rrd_files"] == []
    rrd_dir = out_dir / "rrd"
    assert not rrd_dir.exists() or list(rrd_dir.glob("*.rrd")) == []


def test_worktree_invalid_ref_and_non_git_dir_return_exit_2(tmp_path: Path) -> None:
    # 1. Invalid ref inside a valid git repo
    repo = _init_git_repo(tmp_path / "repo_bad_ref")
    (repo / "policy.py").write_text(HEALTHY_POLICY_CODE, encoding="utf-8")
    cfg_path = _write_yaml(repo / "mujoco-ci.yaml", _worktree_config_dict())
    _commit_all(repo, "init")

    with pytest.raises(ConfigError, match="fetch-depth: 0"):
        resolve_git_commit(repo, "nonexistent-ref-xyz")

    rc_bad_ref = main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--baseline-ref",
            "nonexistent-ref-xyz",
            "--output-dir",
            str(tmp_path / "out_bad_ref"),
        ]
    )
    assert rc_bad_ref == EXIT_ERROR
    assert _worktree_count(repo) == 1

    # 2. Conflicting --baseline-json and --baseline-ref
    rc_conflict = main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--baseline-ref",
            "HEAD",
            "--baseline-json",
            str(tmp_path / "snap.json"),
        ]
    )
    assert rc_conflict == EXIT_ERROR

    # 3. Non-git directory
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    with pytest.raises(ConfigError, match="git repository"):
        resolve_git_repo_root(non_git)

    non_git_cfg = _write_yaml(non_git / "mujoco-ci.yaml", _worktree_config_dict())
    rc_non_git = main(
        [
            "run",
            "--config",
            str(non_git_cfg),
            "--baseline-ref",
            "HEAD",
            "--output-dir",
            str(tmp_path / "out_non_git"),
        ]
    )
    assert rc_non_git == EXIT_ERROR


def test_worktree_reads_baseline_mjcf_from_baseline_commit(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo_mjcf")
    base_xml = BALANCE_BOT_XML.read_text(encoding="utf-8")
    (repo / "scene.xml").write_text(base_xml, encoding="utf-8")
    cfg_path = _write_yaml(
        repo / "mujoco-ci.yaml",
        _worktree_config_dict(
            mjcf="scene.xml",
            controller="mujoco_ci.benchmarks.controllers:HealthyController",
        ),
    )
    _commit_all(repo, "feat: baseline MJCF scene")

    # Commit 2: heavily degrade the MJCF physics (massive pole tip & weak pole motor gear)
    degraded_xml = base_xml.replace(
        '<geom name="pole_tip" type="sphere" pos="0 0 0.60" size="0.05"\n              mass="0.2"',
        '<geom name="pole_tip" type="sphere" pos="0 0 0.60" size="0.05"\n              mass="18.0"',
    ).replace(
        'name="pole_motor" joint="pole_hinge" gear="10"',
        'name="pole_motor" joint="pole_hinge" gear="1"',
    )
    assert degraded_xml != base_xml
    (repo / "scene.xml").write_text(degraded_xml, encoding="utf-8")
    _commit_all(repo, "perf: unintentionally broke pole mass and actuator gear in MJCF")

    out_dir = tmp_path / "out_mjcf"
    rc = main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--baseline-ref",
            "HEAD~1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == EXIT_GATE_FAIL
    assert _worktree_count(repo) == 1

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    # Baseline ran against commit 1's healthy MJCF -> 100% success
    assert summary["baseline"]["aggregate"]["success_rate"] == 1.0
    # Candidate ran against commit 2's broken MJCF -> collapsed / failed
    assert summary["candidate"]["aggregate"]["success_rate"] < 1.0
    assert (
        summary["candidate"]["aggregate"]["control_energy_j"]
        != summary["baseline"]["aggregate"]["control_energy_j"]
    )


def test_worktree_src_package_module_isolation(tmp_path: Path) -> None:
    """Verify dotted module imports under src/ are cleanly isolated from sys.modules."""
    repo = _init_git_repo(tmp_path / "repo_pkg")
    pkg_dir = repo / "src" / "wt_iso_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "ctrl.py").write_text(HEALTHY_POLICY_CODE, encoding="utf-8")
    cfg_path = _write_yaml(
        repo / "mujoco-ci.yaml",
        _worktree_config_dict(controller="wt_iso_pkg.ctrl:MyController"),
    )
    _commit_all(repo, "feat: healthy package controller")

    (pkg_dir / "ctrl.py").write_text(DEGRADED_POLICY_CODE, encoding="utf-8")
    _commit_all(repo, "fix: degraded package controller")

    out_dir = tmp_path / "out_pkg"
    try:
        rc = main(
            [
                "run",
                "--config",
                str(cfg_path),
                "--baseline-ref",
                "HEAD~1",
                "--output-dir",
                str(out_dir),
            ]
        )
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "wt_iso_pkg" or mod_name.startswith("wt_iso_pkg."):
                sys.modules.pop(mod_name, None)

    assert rc == EXIT_GATE_FAIL
    assert _worktree_count(repo) == 1
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["baseline"]["aggregate"]["success_rate"] == 1.0
    assert summary["candidate"]["aggregate"]["success_rate"] == 0.0


def test_resolve_baseline_controller_omitted_vs_explicit_null(tmp_path: Path) -> None:
    cfg_omitted = parse_config_dict(
        {
            "schema_version": 1,
            "mode": "git_worktree",
            "scene": {"mjcf": "builtin:balance_bot"},
            "baseline": {"git_ref": "HEAD~1"},
            "candidate": {"controller": "policy.py:MyCtrl", "params": {"gain": 2.0}},
        },
        config_dir=tmp_path,
    )
    ctrl, params = _resolve_baseline_controller_and_params(cfg_omitted)
    assert ctrl == "policy.py:MyCtrl"
    assert params == {"gain": 2.0}

    cfg_explicit_null = parse_config_dict(
        {
            "schema_version": 1,
            "mode": "git_worktree",
            "scene": {"mjcf": "builtin:balance_bot"},
            "baseline": {"git_ref": "HEAD~1", "controller": None},
            "candidate": {"controller": "policy.py:MyCtrl", "params": {"gain": 2.0}},
        },
        config_dir=tmp_path,
    )
    ctrl_null, params_null = _resolve_baseline_controller_and_params(cfg_explicit_null)
    assert ctrl_null is None
    assert params_null == {}


def test_pr_auto_base_uses_previous_config_params(tmp_path: Path):
    repo = _init_git_repo(tmp_path / "config_diff")
    cfg = _worktree_config_dict(controller="mujoco_ci.benchmarks.controllers:HealthyController")
    cfg["task"] = {"evaluator": "builtin:balance_bot"}
    cfg["candidate"]["params"] = {"target_x": 0.50}
    path = _write_yaml(repo / "robot.yaml", cfg)
    sha = _commit_all(repo, "Reference policy")
    cfg["candidate"]["params"] = {"target_x": 0.4}
    _write_yaml(path, cfg)
    out = tmp_path / "out"
    assert (
        main(["run", "-c", str(path), "--pr-base", sha, "--no-record", "--output-dir", str(out)])
        == 1
    )
    result = json.loads((out / "summary.json").read_text())
    assert result["mode"] == "git_worktree"
    assert result["provenance"]["baseline"]["commit"] == sha
    assert result["provenance"]["baseline"]["params"] == {"target_x": 0.5}
    assert result["provenance"]["candidate"]["params"] == {"target_x": 0.4}
    assert result["baseline"]["aggregate"]["success_rate"] == 1
    assert result["candidate"]["aggregate"]["success_rate"] == 0
    assert _worktree_count(repo) == 1


def test_ghost_uses_previous_dimensions(tmp_path: Path):
    repo = _init_git_repo(tmp_path / "geometry")
    fixture = Path(__file__).resolve().parents[1] / "examples/contact-drift"
    xml = (fixture / "drop.xml").read_text()
    (repo / "drop.xml").write_text(xml)
    cfg = yaml.safe_load((fixture / "mujoco-ci.yaml").read_text())
    cfg["gate"] = {"max_penetration_m": {"max_abs": 0.0001}}
    cfg["simulation"]["seeds"] = [0]
    path = _write_yaml(repo / "robot.yaml", cfg)
    sha = _commit_all(repo, "Old sphere")
    (repo / "drop.xml").write_text(
        xml.replace('size="0.03"', 'size="0.05"').replace("0.35 0.35 0.01", "0.20 0.20 0.01")
    )
    out = tmp_path / "out"
    assert main(["run", "-c", str(path), "--baseline-ref", sha, "--output-dir", str(out)]) == 1
    replay = out / "rrd/seed_0.rrd"
    for name, radius in [("baseline", "0.03"), ("candidate", "0.05")]:
        dump = subprocess.run(
            [
                _find_rerun_cli(),
                "rrd",
                "print",
                "-vvv",
                "--entity",
                f"world/{name}/tip",
                str(replay),
            ],
            text=True,
            check=True,
            capture_output=True,
        )
        assert f"[[{radius}, {radius}, {radius}]]" in dump.stdout
    stats = subprocess.run(
        [_find_rerun_cli(), "rrd", "stats", str(replay)], text=True, check=True, capture_output=True
    )
    assert "world/baseline/static/floor" in stats.stdout + stats.stderr
    assert _worktree_count(repo) == 1


@pytest.mark.parametrize("explicit_params", [None, {}, {"target_x": 0.5}])
def test_renamed_config_never_silently_reuses_candidate_params(tmp_path, explicit_params, capsys):
    repo = _init_git_repo(tmp_path / "renamed")
    cfg = _worktree_config_dict(controller="mujoco_ci.benchmarks.controllers:HealthyController")
    cfg["gate"] = {"success_rate": {"max_drop": 0.05}}
    cfg["candidate"]["params"] = {"target_x": 0.5}
    _write_yaml(repo / "original.yaml", cfg)
    ref = _commit_all(repo, "Original policy")
    cfg["candidate"]["params"] = {"target_x": 0.4}
    if explicit_params is not None:
        cfg["baseline"] = {"params": explicit_params}
    path = _write_yaml(repo / "changed.yaml", cfg)
    out = tmp_path / "output"
    rc = main(["run", "-c", str(path), "--pr-base", ref, "--output-dir", str(out), "--no-record"])
    if explicit_params is None:
        assert rc == EXIT_ERROR
        assert "baseline.params" in capsys.readouterr().err
        assert not (out / "summary.json").exists()
    else:
        assert rc == EXIT_GATE_FAIL
        result = json.loads((out / "summary.json").read_text())
        assert result["baseline"]["aggregate"]["success_rate"] == 1.0
        assert result["candidate"]["aggregate"]["success_rate"] == 0.0
    assert _worktree_count(repo) == 1


def test_first_zero_input_comparison_needs_no_historical_yaml(tmp_path):
    repo = _init_git_repo(tmp_path / "zero")
    xml = Path(__file__).resolve().parents[1] / "examples" / "contact-drift" / "drop.xml"
    shutil.copyfile(xml, repo / "scene.xml")
    ref = _commit_all(repo, "XML only")
    path = repo / "compare.yaml"
    assert main(["init", "--scene", str(repo / "scene.xml"), "-o", str(path)]) == 0
    assert main(["run", "-c", str(path), "--baseline-ref", ref, "--no-record"]) == 0
    assert _worktree_count(repo) == 1
