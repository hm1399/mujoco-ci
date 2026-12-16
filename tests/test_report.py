"""Tests for Markdown PR card rendering, JSON summary schema, and baseline snapshot round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mujoco_ci.config import ConfigError, parse_config_dict
from mujoco_ci.gate import evaluate_gate
from mujoco_ci.report import (
    PR_COMMENT_MARKER,
    build_summary_payload,
    load_baseline_snapshot,
    render_markdown_report,
    save_baseline_snapshot,
    write_reports,
)
from mujoco_ci.runner import load_model, run_batch


def test_markdown_and_json_report_and_snapshot_roundtrip(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "schema_version": 1,
            "name": "report-unit-test",
            "scene": {"mjcf": "builtin:balance_bot", "attitude_body": "pole"},
            "simulation": {"seeds": [0, 1], "max_steps": 250},
            "baseline": {"controller": "mujoco_ci.benchmarks.controllers:HealthyController"},
            "candidate": {"controller": "mujoco_ci.benchmarks.controllers:DegradedController"},
            "gate": {
                "success_rate": {"min_abs": 0.8, "max_drop": 0.05},
                "max_penetration_m": {"max_abs": 0.02, "max_delta": 0.005},
                "peak_joint_torque_nm": {"max_abs": 40.0, "max_ratio": 1.2},
            },
        },
        config_dir=tmp_path,
    )
    model = load_model(cfg.resolve_mjcf_path())
    base = run_batch(model, cfg, cfg.baseline.controller, cfg.baseline.params)
    cand = run_batch(model, cfg, cfg.candidate.controller, cfg.candidate.params)

    # Round-trip Mode B baseline snapshot
    snap_path = tmp_path / "baseline.json"
    save_baseline_snapshot(snap_path, cfg, base.aggregate, base.episodes)
    loaded_agg, loaded_eps = load_baseline_snapshot(snap_path)
    assert loaded_agg == base.aggregate
    assert loaded_eps == base.episodes

    gate_res = evaluate_gate(
        cfg.gate,
        candidate_agg=cand.aggregate,
        candidate_episodes=list(cand.episodes),
        baseline_agg=loaded_agg,
        baseline_episodes=list(loaded_eps),
    )
    assert gate_res.passed is False

    fake_rrds = [tmp_path / "rrd" / "seed_0.rrd"]
    md = render_markdown_report(cfg, gate_res, fake_rrds)
    assert md.startswith(PR_COMMENT_MARKER)
    assert "❌ MuJoCo CI Regression Gate: FAILED" in md
    assert "Success Rate" in md
    assert "Max Penetration (mm)" in md
    assert f"{cand.aggregate.max_penetration_m * 1000:.2f}" in md
    assert "20.00 mm" in md and "5.00 mm" in md
    assert "seed_0.rrd" in md
    assert "https://app.rerun.io" in md

    md_path = tmp_path / "out" / "report.md"
    json_path = tmp_path / "out" / "summary.json"
    payload = build_summary_payload(
        config=cfg,
        gate_result=gate_res,
        candidate_agg=cand.aggregate,
        candidate_episodes=cand.episodes,
        baseline_agg=loaded_agg,
        baseline_episodes=loaded_eps,
        markdown_path=md_path,
        rrd_files=fake_rrds,
    )
    write_reports(md_path, json_path, md, payload)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["passed"] is False
    assert saved["exit_code"] == 1
    assert saved["baseline"]["aggregate"]["success_rate"] == 1.0
    assert saved["candidate"]["aggregate"]["success_rate"] == 0.0
    assert len(saved["gate_checks"]) >= 6

    with pytest.raises(ConfigError, match="failed report"):
        load_baseline_snapshot(json_path)
    # A passing summary is still a valid snapshot.
    passed = evaluate_gate(cfg.gate, base.aggregate, list(base.episodes))
    payload = build_summary_payload(
        cfg, passed, base.aggregate, base.episodes, None, None, md_path, []
    )
    write_reports(md_path, json_path, "", payload)
    assert load_baseline_snapshot(json_path) == (base.aggregate, base.episodes)
