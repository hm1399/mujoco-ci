"""Public CLI and reusable comparison contracts."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from mujoco_ci.cli import main
from mujoco_ci.config import ConfigError, parse_config_dict
from mujoco_ci.profiles import PROFILES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE = yaml.safe_load((EXAMPLES / "mujoco-ci.yaml").read_text())


def run(folder, cfg, *args):
    path = folder / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return main(["run", "-c", str(path), "--output-dir", str(folder / "out"), *map(str, args)])


def result(folder):
    return json.loads((folder / "out/summary.json").read_text())


def test_fixed_task_rejects_an_easier_goal(tmp_path):
    cfg = deepcopy(EXAMPLE)
    cfg["candidate"]["params"] = {"target_x": 0.4}
    assert run(tmp_path, cfg, "--no-record") == 1
    data = result(tmp_path)
    assert data["candidate"]["aggregate"]["success_rate"] == 0
    assert data["baseline"]["aggregate"]["success_rate"] == 1
    assert set(data["regressed_seeds"]) == set(range(5))
    assert all(
        ep["success_source"] == "builtin:balance_bot" for ep in data["candidate"]["episodes"]
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_init_profiles_do_not_overwrite(tmp_path, profile):
    out = tmp_path / "cfg.yaml"
    xml = EXAMPLES / "contact-drift/drop.xml"
    args = ["init", "--scene", str(xml), "--profile", profile, "-o", str(out)]
    assert main(args) == 0
    raw = yaml.safe_load(out.read_text())
    assert (out.parent / raw["scene"]["mjcf"]).resolve() == xml
    assert raw["scene"]["monitor_attitude"] == (profile == "locomotion")
    assert main(args) == 2


@pytest.mark.parametrize(
    "rule",
    [{"min_abs": float("nan")}, {"min_abs": 1.1}, {"max_drop": -1}, {"min_abs": float("inf")}, {}],
)
def test_bad_thresholds_are_configuration_errors(tmp_path, rule):
    with pytest.raises(ConfigError):
        parse_config_dict({**EXAMPLE, "gate": {"success_rate": rule}}, tmp_path)


def test_no_rules_do_not_advertise_a_pass(tmp_path):
    assert (
        run(tmp_path, {"scene": {"mjcf": "builtin:balance_bot"}, "simulation": {"max_steps": 1}})
        == 0
    )
    assert result(tmp_path)["monitor_only"]
    report = (tmp_path / "out/report.md").read_text()
    assert "MONITOR ONLY" in report and "✅" not in report
    assert "Task completion was not evaluated" in report


def test_custom_metrics_and_task(tmp_path):
    (tmp_path / "judge.py").write_text(
        "def cost(m,d,i): return 10. if i==2 else 0.\ndef reached(m,d,i): return i==3\n"
    )
    cfg = {
        "scene": {"mjcf": "builtin:balance_bot", "monitor_attitude": False},
        "task": {"evaluator": "judge.py:reached"},
        "metrics": {
            "peak_error": {"function": "judge.py:cost"},
            "final_error": {"function": "judge.py:cost", "reduce": "final"},
        },
        "gate": {"peak_error": {"max_abs": 5}, "final_error": {"max_abs": 0}},
    }
    assert run(tmp_path, cfg, "--no-record") == 1
    data = result(tmp_path)
    assert data["candidate"]["aggregate"]["custom"] == {"peak_error": 10.0, "final_error": 0.0}
    assert data["candidate"]["episodes"][0]["events"]["peak_error"]["step"] == 3
    assert data["candidate"]["episodes"][0]["steps_taken"] == 4
    assert all(c["passed"] == (c["metric"] != "peak_error") for c in data["gate_checks"])
    assert "Attitude Instability" not in (tmp_path / "out/report.md").read_text()
    with pytest.raises(ConfigError):
        parse_config_dict({**cfg, "gate": {"attitude_instability_rate": {"max_abs": 0}}}, tmp_path)


def test_snapshot_validation_promotion_and_collision(tmp_path):
    snap = tmp_path / "base.json"
    cfg = {**deepcopy(EXAMPLE), "mode": "baseline_json"}
    assert run(tmp_path, cfg, "--save-baseline", snap) == 0
    original = snap.read_bytes()
    args = ["--baseline-json", snap, "--no-record"]
    assert run(tmp_path, cfg, *args, "--save-baseline", snap) == 2
    assert run(tmp_path, cfg, *args) == 0
    cfg["simulation"]["max_steps"] += 1
    assert run(tmp_path, cfg, *args) == 2
    cfg["simulation"]["max_steps"] -= 1
    cfg["candidate"]["params"] = {"target_x": 0.4}
    other = tmp_path / "other.json"
    assert run(tmp_path, cfg, *args, "--save-baseline", other) == 1
    assert not other.exists() and snap.read_bytes() == original
    malformed = json.loads(original)
    malformed["aggregate"]["success_rate"] = 0.3
    snap.write_text(json.dumps(malformed))
    assert run(tmp_path, cfg, *args) == 2


def test_recording_priority_and_first_crossing(tmp_path):
    raw = yaml.safe_load((EXAMPLES / "contact-drift/mujoco-ci.yaml").read_text())
    xml = (EXAMPLES / "contact-drift/drop.xml").read_text()
    cfg = {**raw, "mode": "baseline_json", "recording": {"enabled": False}}
    snap = tmp_path / "saved.json"
    (tmp_path / "drop.xml").write_text(xml)
    assert run(tmp_path, cfg, "--save-baseline", snap) == 0
    (tmp_path / "drop.xml").write_text(xml.replace("0.02 1", "0.04 1"))
    cfg["recording"] = {"enabled": True, "max_failed_rrds": 2}
    assert run(tmp_path, cfg, "--baseline-json", snap) == 1
    data = result(tmp_path)
    eps = data["candidate"]["episodes"]
    base = data["baseline"]["episodes"]
    key = "max_penetration_m"
    worst = max(eps, key=lambda ep: ep[key])
    paired = max(eps, key=lambda ep: ep[key] - base[ep["seed"]][key])
    assert data["failed_seeds"][:2] == [worst["seed"], paired["seed"]]
    assert [Path(p).stem for p in data["artifacts"]["rrd_files"]] == [
        f"seed_{worst['seed']}",
        f"seed_{paired['seed']}",
    ]
    assert worst["events"]["first_exceeded." + key]["step"] <= worst["events"][key]["step"]
    report = (tmp_path / "out/report.md").read_text()
    assert "floor" in report and "tip" in report
