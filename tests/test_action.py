"""Exercise the composite action's actual shell step using a separate caller repository."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from tests.test_worktree import _commit_all, _init_git_repo

ROOT = Path(__file__).resolve().parents[1]


def test_caller_repo_modes_and_error_after_success(tmp_path):
    repo = _init_git_repo(tmp_path / "caller")
    fixture = ROOT / "examples" / "contact-drift"
    shutil.copyfile(fixture / "drop.xml", repo / "drop.xml")
    cfg = yaml.safe_load((fixture / "mujoco-ci.yaml").read_text())
    cfg["mode"] = "dual_entrypoint"
    cfg["recording"]["max_failed_rrds"] = 2
    (repo / "mujoco-ci.yaml").write_text(yaml.safe_dump(cfg))
    sha = _commit_all(repo, "Base")
    work = tmp_path / "job"
    work.mkdir()
    (work / "mujoco-ci-venv").symlink_to(
        Path(sys.executable).parent.parent, target_is_directory=True
    )
    outputs = work / "output"
    summary = work / "step-summary"

    def invoke(*, block="false", config="mujoco-ci.yaml"):
        outputs.write_text("")
        summary.write_text("")
        env = dict(
            os.environ,
            PR_BASE=sha,
            BASE_REF="",
            SNAPSHOT="",
            SAVE_SNAPSHOT="",
            BLOCK=block,
            RECORD="true",
            CONFIG=config,
            COMPARE_PR="true",
            RUNNER_TEMP=str(work),
            OUT_DIR=str(work / "run"),
            GITHUB_OUTPUT=str(outputs),
            GITHUB_STEP_SUMMARY=str(summary),
        )
        proc = subprocess.run(
            ["bash", str(ROOT / "scripts/run-action.sh")],
            env=env,
            cwd=repo,
            text=True,
            capture_output=True,
        )
        out = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
        return proc.returncode, out

    rc, vals = invoke()
    assert rc == 0 and vals["passed"] == "true"
    assert json.loads(Path(vals["report_json"]).read_text())["mode"] == "git_worktree"
    assert "PASSED" in summary.read_text()
    rc, vals = invoke(config="missing.yaml")
    assert rc == 2 and vals["passed"] == "false" and "report_markdown" not in vals
    assert not summary.read_text()
    xml = repo / "drop.xml"
    xml.write_text(xml.read_text().replace("0.02 1", "0.04 1"))
    rc, vals = invoke()
    assert rc == 0 and vals["exit_code"] == "1" and vals["passed"] == "false"
    assert len(list(Path(vals["rrd_dir"]).glob("*.rrd"))) == 2
    assert "FAILED" in summary.read_text()
    assert invoke(block="true")[0] == 1
