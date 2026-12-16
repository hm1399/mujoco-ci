"""Tests for failure-only Rerun (.rrd) recording and `rerun rrd verify` validation."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mujoco_ci.config import parse_config_dict
from mujoco_ci.recorder import record_failed_seed_rrd
from mujoco_ci.runner import load_model, run_batch


def _find_rerun_cli() -> str:
    candidate = Path(sys.executable).parent / "rerun"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("rerun")
    assert found is not None, "rerun CLI executable must be installed in the test environment"
    return found


@pytest.mark.parametrize("prefer_mjcf_tree", [True, False])
def test_record_ghost_overlay_rrd_passes_rerun_verify(
    tmp_path: Path,
    prefer_mjcf_tree: bool,
) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "rrd-verify-test",
            "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
            "simulation": {"seeds": [0], "max_steps": 200},
            "baseline": {"controller": "mujoco_ci.benchmarks.controllers:HealthyController"},
            "candidate": {"controller": "mujoco_ci.benchmarks.controllers:DegradedController"},
        },
        config_dir=tmp_path,
    )
    mjcf_path = cfg.resolve_mjcf_path()
    model = load_model(mjcf_path)

    base = run_batch(
        model, cfg, cfg.baseline.controller, cfg.baseline.params, capture_trajectories=True
    )
    cand = run_batch(
        model, cfg, cfg.candidate.controller, cfg.candidate.params, capture_trajectories=True
    )

    rrd_path = tmp_path / f"seed_0_tree_{prefer_mjcf_tree}.rrd"
    out = record_failed_seed_rrd(
        output_path=rrd_path,
        model=model,
        seed=0,
        candidate_traj=cand.trajectories[0],
        baseline_traj=base.trajectories[0],
        mjcf_path=mjcf_path,
        prefer_mjcf_tree=prefer_mjcf_tree,
    )

    assert out.is_file()
    size = out.stat().st_size
    assert 10_000 < size < 2_000_000, f"Unexpected .rrd size: {size} bytes"

    verify = subprocess.run(
        [_find_rerun_cli(), "rrd", "verify", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify.returncode == 0, f"rerun rrd verify failed: {verify.stdout}\n{verify.stderr}"


def test_record_candidate_only_mode_b_rrd_passes_verify(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "rrd-mode-b-test",
            "mode": "baseline_json",
            "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
            "simulation": {"seeds": [2], "max_steps": 150},
            "candidate": {"controller": "mujoco_ci.benchmarks.controllers:DegradedController"},
        },
        config_dir=tmp_path,
    )
    mjcf_path = cfg.resolve_mjcf_path()
    model = load_model(mjcf_path)
    cand = run_batch(
        model, cfg, cfg.candidate.controller, cfg.candidate.params, capture_trajectories=True
    )

    rrd_path = tmp_path / "seed_2_cand_only.rrd"
    record_failed_seed_rrd(
        output_path=rrd_path,
        model=model,
        seed=2,
        candidate_traj=cand.trajectories[2],
        baseline_traj=None,
        mjcf_path=mjcf_path,
        prefer_mjcf_tree=True,
    )

    assert rrd_path.is_file()
    assert rrd_path.stat().st_size > 5_000
    verify = subprocess.run(
        [_find_rerun_cli(), "rrd", "verify", str(rrd_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify.returncode == 0, verify.stderr


def test_unbounded_static_floor_survives_tree_import(tmp_path):
    xml = tmp_path / "scene.xml"
    xml.write_text("""<mujoco><worldbody>
        <geom type="plane" name="floor" size="0 0 .05"/>
        <body name="pad" pos="0 0 .1">
        <joint type="slide" name="j"/>
        <geom type="sphere" size=".04" mass="1" name="tip"/>
        </body></worldbody></mujoco>""")
    cfg = parse_config_dict(
        {"scene": {"mjcf": "scene.xml"}, "simulation": {"seeds": [0], "max_steps": 5}}, tmp_path
    )
    m = load_model(xml)
    run = run_batch(m, cfg, None, {}, capture_trajectories=True)
    path = tmp_path / "unbounded.rrd"
    record_failed_seed_rrd(path, m, 0, run.trajectories[0], mjcf_path=xml, prefer_mjcf_tree=True)
    rerun = _find_rerun_cli()
    subprocess.run([rerun, "rrd", "verify", str(path)], check=True)
    result = subprocess.run(
        [rerun, "rrd", "print", "-vvv", "--entity", "world/static/floor", str(path)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Boxes3D:half_sizes" in result.stdout
    assert "Transform3D:translation" in result.stdout
