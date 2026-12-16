"""Markdown PR report card, JSON summary output, and baseline snapshot serialization."""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import mujoco

from mujoco_ci.config import ConfigError, RunConfig
from mujoco_ci.gate import GateCheck, GateResult
from mujoco_ci.metrics import AggregateMetrics, EpisodeMetrics, aggregate_episodes
from mujoco_ci.provenance import check_compatible, comparison

PR_COMMENT_MARKER = "<!-- mujoco-ci-report -->"

METRIC_LABELS: dict[str, str] = {
    "success_rate": "Success Rate",
    "task_duration_s": "Task Duration (s)",
    "max_penetration_m": "Max Penetration (mm)",
    "peak_joint_torque_nm": "Peak Joint Torque (N·m)",
    "peak_joint_force_n": "Peak Joint Force (N)",
    "control_energy_j": "Absolute mechanical work (J)",
    "attitude_instability_rate": "Attitude Instability Rate",
    "diverged_count": "Diverged episodes",
}


def _fmt_metric(metric: str, value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    prefix = "+" if signed and value > 0 else ""
    if metric in {"success_rate", "attitude_instability_rate"}:
        return f"{prefix}{value * 100.0:.1f}%"
    if metric == "max_penetration_m":
        return f"{prefix}{1000 * value:.2f}"
    if metric == "diverged_count":
        return f"{prefix}{int(round(value))}"
    return f"{prefix}{value:.2f}"


def _short_list(seeds: tuple[int, ...]) -> str:
    shown = ", ".join(map(str, seeds[:8]))
    return shown if len(seeds) <= 8 else f"{shown} … ({len(seeds)} total)"


def render_markdown_report(
    config: RunConfig,
    gate_result: GateResult,
    rrd_files: list[Path],
    *,
    candidate_episodes: tuple[EpisodeMetrics, ...] = (),
    baseline_episodes: tuple[EpisodeMetrics, ...] = (),
    candidate_info: dict | None = None,
    baseline_info: dict | None = None,
    recording_note: str = "",
) -> str:
    """Render concise GitHub PR comparison table with idempotent HTML comment marker."""
    icon = "✅" if gate_result.passed else "❌"
    status_word = "PASSED" if gate_result.passed else "FAILED"
    monitored = not any(c.enforced for c in gate_result.checks)
    if monitored:
        icon, status_word = "ℹ️", "MONITOR ONLY"
    seeds_str = ", ".join(str(s) for s in config.simulation.seeds)
    failed_str = (
        ", ".join(str(s) for s in gate_result.failed_seeds) if gate_result.failed_seeds else "none"
    )

    lines = [
        PR_COMMENT_MARKER,
        f"## {icon} MuJoCo CI Regression Gate: {status_word} (`{config.name}`)",
        "",
        (
            f"- **Mode**: `{config.mode}` | **Seeds**: `{len(config.simulation.seeds)}` "
            f"(`{seeds_str}`) | **Failed Seeds**: `{failed_str}`"
        ),
    ]

    description = []
    if candidate_info and candidate_info.get("commit"):
        description.append(f"- Candidate HEAD `{candidate_info['commit'][:12]}` (working files)")
    if baseline_info and baseline_info.get("commit"):
        description.append(f"- Baseline `{baseline_info['commit'][:12]}`")
    if baseline_info and baseline_info.get("params_source"):
        description.append(f"- Baseline parameters · {baseline_info['params_source']}")
    source = candidate_episodes[0].success_source if candidate_episodes else config.task.evaluator
    if source == "stability":
        description.append("- Stability only. Task completion was not evaluated.")
    elif source == "controller":
        description.append("- Success reported by the controller at termination.")
    else:
        description.append(f"- Evaluator `{source}`")
    if gate_result.regressed_seeds:
        description.append(
            "- Previously successful seeds now failing: " + _short_list(gate_result.regressed_seeds)
        )
    if (
        gate_result.unsuccessful_seeds
        and gate_result.unsuccessful_seeds != gate_result.regressed_seeds
    ):
        description.append(
            "- Unsuccessful episodes: " + _short_list(gate_result.unsuccessful_seeds)
        )
    if len(config.simulation.seeds) > 10:
        lines[3] = (
            f"- **Mode**: `{config.mode}` | **Seeds**: {len(config.simulation.seeds)}"
            f" | **Flagged**: {len(gate_result.failed_seeds)}"
        )
    lines.extend(description)
    table = [
        "",
        "| Metric | Baseline | Candidate | Delta | Gate Rule | Status |",
        "| :--- | ---: | ---: | ---: | :--- | :---: |",
    ]
    observed = []
    checked = []

    for chk in sorted(gate_result.checks, key=lambda c: (c.passed, not c.enforced)):
        if not config.scene.monitor_attitude and chk.metric == "attitude_instability_rate":
            continue
        label = METRIC_LABELS.get(chk.metric, chk.metric)
        if source == "stability" and chk.metric == "success_rate":
            label = "Stable completion rate"
        if source == "stability" and chk.metric == "task_duration_s":
            label = "Episode horizon (s)"
        base_s = _fmt_metric(chk.metric, chk.baseline)
        cand_s = _fmt_metric(chk.metric, chk.candidate)
        delta_s = _fmt_metric(chk.metric, chk.delta, signed=True)
        mark = ("✅" if chk.passed else "❌") if chk.enforced else "Observed only"
        (checked if chk.enforced else observed).append(
            f"| {label} | {base_s} | {cand_s} | {delta_s} | `{chk.rule_summary}` | {mark} |"
        )
    if checked:
        lines.extend(table + checked)

    failed_checks: list[GateCheck] = [c for c in gate_result.checks if not c.passed]
    if failed_checks:
        lines.append("")
        lines.append("### Gate Failures")
        for chk in failed_checks:
            if chk.metric == "max_penetration_m" and chk.delta is not None:
                lines.append(f"- Peak contact depth changed by {1000 * chk.delta:+.2f} mm.")
            else:
                lines.append(f"- `{chk.metric}`: {chk.reason}")

        bases = {ep.seed: ep for ep in baseline_episodes}
        for seed in gate_result.failed_seeds[:2]:
            ep = next((e for e in candidate_episodes if e.seed == seed), None)
            if ep is None:
                continue
            for check in failed_checks:
                metric = check.metric if check.metric != "diverged_count" else "diverged"
                event = ep.events.get(metric)
                if event:
                    extra = f" · {event.source}" if event.source else ""
                    first = ep.events.get("first_exceeded." + metric)
                    if first:
                        extra += f" · first threshold crossing at step {first.step}"
                    if metric == "max_penetration_m":
                        extra += f" · {1000 * ep.max_penetration_m:.2f} mm"
                        if seed in bases:
                            extra += f" (base {1000 * bases[seed].max_penetration_m:.2f} mm)"
                    lines.append(
                        f"- Seed {seed} · {metric} · step {event.step} "
                        f"({event.time_s:.4g} s){extra}"
                    )
    if recording_note:
        lines.extend(["", recording_note])
    if rrd_files:
        names = ", ".join(f"`{p.name}`" for p in rrd_files)
        first_name = rrd_files[0].name
        lines.extend(
            [
                "",
                "### 3D Failure Evidence (`.rrd`)",
                f"- Recorded {len(rrd_files)} of {len(gate_result.failed_seeds)} "
                f"flagged seeds: {names}",
                f"- Inspect: drag `.rrd` into `https://app.rerun.io` or run `rerun {first_name}`",
            ]
        )

    if observed:
        if checked:
            lines.extend(["", "<details><summary>Observed only · no active threshold</summary>"])
        lines.extend(table + observed)
        if checked:
            lines.extend(["", "</details>"])
    return "\n".join(lines) + "\n"


def _environment_info() -> dict[str, str]:
    try:
        rerun_version = version("rerun-sdk")
    except PackageNotFoundError:
        rerun_version = "not installed"
    return {
        "python": platform.python_version(),
        "mujoco": getattr(mujoco, "__version__", "unknown"),
        "rerun_sdk": rerun_version,
        "platform": f"{platform.system()}_{platform.machine()}",
        "executable": Path(sys.executable).name,
    }


def build_summary_payload(
    config: RunConfig,
    gate_result: GateResult,
    candidate_agg: AggregateMetrics,
    candidate_episodes: tuple[EpisodeMetrics, ...],
    baseline_agg: AggregateMetrics | None,
    baseline_episodes: tuple[EpisodeMetrics, ...] | None,
    markdown_path: Path,
    rrd_files: list[Path],
    *,
    candidate_info: dict | None = None,
    baseline_info: dict | None = None,
    recording_note: str = "",
) -> dict[str, Any]:
    """Build machine-readable JSON summary matching docs/ARCHITECTURE.md §5.2."""
    baseline_section: dict[str, Any] | None = None
    if baseline_agg is not None:
        baseline_section = {
            "aggregate": baseline_agg.to_dict(),
            "episodes": [ep.to_dict() for ep in (baseline_episodes or ())],
        }

    return {
        "schema_version": config.schema_version,
        "name": config.name,
        "mode": config.mode,
        "passed": gate_result.passed,
        "exit_code": gate_result.exit_code,
        "config_hash": config.config_hash,
        "environment": _environment_info(),
        "seeds": list(config.simulation.seeds),
        "baseline": baseline_section,
        "candidate": {
            "aggregate": candidate_agg.to_dict(),
            "episodes": [ep.to_dict() for ep in candidate_episodes],
        },
        "provenance": {"candidate": candidate_info, "baseline": baseline_info},
        "comparison": candidate_info["comparison"] if candidate_info else _contract(config),
        "monitor_only": not any(c.enforced for c in gate_result.checks),
        "regressed_seeds": list(gate_result.regressed_seeds),
        "unsuccessful_seeds": list(gate_result.unsuccessful_seeds),
        "gate_checks": [c.to_dict() for c in gate_result.checks],
        "failed_seeds": list(gate_result.failed_seeds),
        "artifacts": {
            "recording_note": recording_note,
            "markdown_report": str(markdown_path),
            "rrd_files": [str(p) for p in rrd_files],
        },
    }


def write_reports(
    markdown_path: Path,
    json_path: Path,
    markdown_content: str,
    summary_payload: dict[str, Any],
) -> None:
    """Persist Markdown PR card and JSON summary to disk."""
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown_content, encoding="utf-8")
    json_path.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _contract(config: RunConfig) -> dict:
    from mujoco_ci.runner import load_model

    return comparison(config, load_model(config.resolve_mjcf_path()))


def save_baseline_snapshot(
    snapshot_path: Path,
    config: RunConfig,
    aggregate: AggregateMetrics,
    episodes: tuple[EpisodeMetrics, ...],
    *,
    candidate_info: dict | None = None,
) -> Path:
    """Atomically promote a successful candidate, never a failed comparison."""
    if aggregate.diverged_count:
        raise ConfigError("Cannot save a diverged baseline.")
    payload = {
        "schema_version": config.schema_version,
        "name": config.name,
        "config_hash": config.config_hash,
        "environment": _environment_info(),
        "seeds": list(config.simulation.seeds),
        "comparison": candidate_info["comparison"] if candidate_info else _contract(config),
        "provenance": {"candidate": candidate_info},
        "aggregate": aggregate.to_dict(),
        "episodes": [ep.to_dict() for ep in episodes],
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        dir=snapshot_path.parent, delete=False, mode="w", encoding="utf-8"
    ) as temp:
        temp.write(body)
    try:
        os.replace(temp.name, snapshot_path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return snapshot_path


def _finite_tree(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    return True


def read_snapshot(snapshot_path: Path, expected: dict | None = None):
    if not snapshot_path.is_file():
        raise ConfigError(f"Baseline snapshot file not found: {snapshot_path}")
    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1 or not _finite_tree(raw):
            raise ConfigError("Invalid snapshot version or non-finite data.")
        if raw.get("passed") is False:
            raise ConfigError("A failed report cannot serve as a baseline.")
        if expected is not None:
            check_compatible(expected, raw.get("comparison", {}))
        section = raw.get("candidate", raw)
        items = section["episodes"]
        if not isinstance(items, list) or not items:
            raise ConfigError("Expected non-empty baseline episodes.")
        if any(
            type(e[k]) is not bool
            for e in items
            for k in ("success", "diverged", "attitude_unstable")
        ):
            raise ConfigError("Invalid episode flag in snapshot.")
        eps = tuple(EpisodeMetrics.from_dict(e) for e in items)
        agg = AggregateMetrics.from_dict(section["aggregate"])
        if not _finite_tree(agg.to_dict()) or any(not _finite_tree(e.to_dict()) for e in eps):
            raise ConfigError("Non-finite snapshot metric.")
        if expected is not None:
            names = set(expected["metrics"])
            if set(agg.custom) != names or any(set(ep.custom) != names for ep in eps):
                raise ConfigError("Baseline metrics differ from the declared comparison.")
            if "peak_joint_force_n" not in section["aggregate"] or any(
                "peak_joint_force_n" not in row for row in items
            ):
                raise ConfigError("Baseline is missing peak_joint_force_n.")
        seeds = [ep.seed for ep in eps]
        if (
            seeds != raw["seeds"]
            or len(set(seeds)) != len(seeds)
            or (expected is not None and seeds != expected["simulation"]["seeds"])
        ):
            raise ConfigError("Baseline seed list differs or has duplicates.")
        if agg.diverged_count or agg != aggregate_episodes(list(eps)):
            raise ConfigError("Diverged or inconsistent baseline aggregates.")
        info = raw.get("provenance", {}).get("candidate")
        return agg, eps, info
    except ConfigError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ConfigError(f"Invalid baseline snapshot '{snapshot_path}': {exc}") from exc


def load_baseline_snapshot(
    snapshot_path: Path,
) -> tuple[AggregateMetrics, tuple[EpisodeMetrics, ...]]:
    agg, eps, _ = read_snapshot(snapshot_path)
    return agg, eps
