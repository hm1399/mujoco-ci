"""Configuration schema, YAML loading, validation, and hashing for mujoco-ci."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mujoco_ci.benchmarks import resolve_builtin_scene

VALID_MODES = frozenset({"dual_entrypoint", "baseline_json", "git_worktree"})
METRIC_KEYS = (
    "success_rate",
    "task_duration_s",
    "max_penetration_m",
    "peak_joint_torque_nm",
    "peak_joint_force_n",
    "control_energy_j",
    "attitude_instability_rate",
)


class ConfigError(ValueError):
    """Raised when mujoco-ci.yaml is invalid or incomplete."""


@dataclass(frozen=True)
class SceneConfig:
    mjcf: str
    attitude_body: str | None = None
    ignore_geom_pairs: tuple[tuple[str, str], ...] = ()
    monitor_attitude: bool = True


@dataclass(frozen=True)
class TaskConfig:
    evaluator: str = "auto"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CustomMetric:
    function: str
    reduce: str = "peak"


@dataclass(frozen=True)
class SimulationConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    max_steps: int = 300
    control_decimation: int = 1
    reset_noise_qpos: float = 0.02
    reset_noise_qvel: float = 0.02
    attitude_max_tilt_deg: float = 30.0


@dataclass(frozen=True)
class EntrypointConfig:
    controller: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    snapshot_path: str | None = None
    git_ref: str | None = None
    controller_specified: bool = False
    params_specified: bool = False


@dataclass(frozen=True)
class MetricRule:
    min_abs: float | None = None
    max_abs: float | None = None
    max_drop: float | None = None
    max_delta: float | None = None
    max_ratio: float | None = None

    def is_empty(self) -> bool:
        return all(
            v is None
            for v in (self.min_abs, self.max_abs, self.max_drop, self.max_delta, self.max_ratio)
        )


@dataclass(frozen=True)
class GateConfig:
    rules: dict[str, MetricRule] = field(default_factory=dict)


@dataclass(frozen=True)
class RecordingConfig:
    enabled: bool = True
    output_dir: str = "artifacts/rrd"
    fps: int = 25
    max_failed_rrds: int = 5
    prefer_mjcf_tree: bool = True


@dataclass(frozen=True)
class ReportConfig:
    markdown_path: str = "artifacts/report.md"
    json_path: str = "artifacts/summary.json"


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    name: str
    mode: str
    scene: SceneConfig
    simulation: SimulationConfig
    baseline: EntrypointConfig
    candidate: EntrypointConfig
    gate: GateConfig
    recording: RecordingConfig
    report: ReportConfig
    config_dir: Path
    config_hash: str
    task: TaskConfig = field(default_factory=TaskConfig)
    metrics: dict[str, CustomMetric] = field(default_factory=dict)
    config_file: Path | None = None

    def resolve_mjcf_path(self) -> Path:
        """Resolve scene.mjcf to an existing file on disk."""
        spec = self.scene.mjcf
        if spec.startswith("builtin:"):
            try:
                return resolve_builtin_scene(spec)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        path = Path(spec)
        if not path.is_absolute():
            path = (self.config_dir / path).resolve()
        if not path.is_file():
            raise ConfigError(f"MJCF scene file not found: {path}")
        return path

    def resolve_path(self, raw: str) -> Path:
        """Resolve a config-relative output or snapshot path."""
        path = Path(raw)
        if not path.is_absolute():
            path = (self.config_dir / path).resolve()
        return path


def _check_allowed_keys(data: dict[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")


def _as_dict(value: Any, section: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{section}' must be a mapping, got {type(value).__name__}")
    return value


def _opt_float(data: dict[str, Any], key: str, section: str) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ConfigError(f"'{section}.{key}' must be a number, got {val!r}")
    return float(val)


def _req_positive_int(data: dict[str, Any], key: str, default: int, section: str) -> int:
    val = data.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"'{section}.{key}' must be a positive integer, got {val!r}")
    return val


def _req_nonneg_float(data: dict[str, Any], key: str, default: float, section: str) -> float:
    val = data.get(key, default)
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val < 0
    ):
        raise ConfigError(f"'{section}.{key}' must be a non-negative number, got {val!r}")
    return float(val)


def _parse_scene(raw: dict[str, Any]) -> SceneConfig:
    _check_allowed_keys(
        raw, {"mjcf", "attitude_body", "ignore_geom_pairs", "monitor_attitude"}, "scene"
    )
    monitor = raw.get("monitor_attitude", True)
    if not isinstance(monitor, bool):
        raise ConfigError("scene.monitor_attitude must be a boolean.")
    mjcf = raw.get("mjcf")
    if not isinstance(mjcf, str) or not mjcf.strip():
        raise ConfigError("'scene.mjcf' is required and must be a non-empty string.")
    attitude_body = raw.get("attitude_body")
    if attitude_body is not None and (
        not isinstance(attitude_body, str) or not attitude_body.strip()
    ):
        raise ConfigError("'scene.attitude_body' must be a non-empty string or null.")
    raw_pairs = raw.get("ignore_geom_pairs", [])
    if not isinstance(raw_pairs, list):
        raise ConfigError("'scene.ignore_geom_pairs' must be a list of [geom_a, geom_b] pairs.")
    pairs: list[tuple[str, str]] = []
    for idx, item in enumerate(raw_pairs):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not all(isinstance(x, str) and x.strip() for x in item)
        ):
            raise ConfigError(
                f"'scene.ignore_geom_pairs[{idx}]' must be a pair of non-empty geom names."
            )
        pairs.append((item[0].strip(), item[1].strip()))
    return SceneConfig(
        mjcf=mjcf.strip(),
        attitude_body=attitude_body.strip() if attitude_body else None,
        ignore_geom_pairs=tuple(pairs),
        monitor_attitude=monitor,
    )


def _parse_simulation(raw: dict[str, Any]) -> SimulationConfig:
    _check_allowed_keys(
        raw,
        {
            "seeds",
            "max_steps",
            "control_decimation",
            "reset_noise_qpos",
            "reset_noise_qvel",
            "attitude_max_tilt_deg",
        },
        "simulation",
    )
    raw_seeds = raw.get("seeds", [0, 1, 2, 3, 4])
    if (
        not isinstance(raw_seeds, list)
        or not raw_seeds
        or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in raw_seeds)
    ):
        raise ConfigError("'simulation.seeds' must be a non-empty list of non-negative integers.")
    if len(set(raw_seeds)) != len(raw_seeds):
        raise ConfigError("'simulation.seeds' must not contain duplicate seeds.")
    max_steps = _req_positive_int(raw, "max_steps", 300, "simulation")
    control_decimation = _req_positive_int(raw, "control_decimation", 1, "simulation")
    noise_qpos = _req_nonneg_float(raw, "reset_noise_qpos", 0.02, "simulation")
    noise_qvel = _req_nonneg_float(raw, "reset_noise_qvel", 0.02, "simulation")
    max_tilt = _req_nonneg_float(raw, "attitude_max_tilt_deg", 30.0, "simulation")
    if max_tilt <= 0.0 or max_tilt > 180.0:
        raise ConfigError("'simulation.attitude_max_tilt_deg' must be in (0, 180].")
    return SimulationConfig(
        seeds=tuple(raw_seeds),
        max_steps=max_steps,
        control_decimation=control_decimation,
        reset_noise_qpos=noise_qpos,
        reset_noise_qvel=noise_qvel,
        attitude_max_tilt_deg=max_tilt,
    )


def _parse_entrypoint(raw: dict[str, Any], section: str) -> EntrypointConfig:
    allowed = {"controller", "params"}
    if section == "baseline":
        allowed.update({"snapshot_path", "git_ref"})
    _check_allowed_keys(raw, allowed, section)

    controller_specified = "controller" in raw
    params_specified = "params" in raw

    controller = raw.get("controller")
    if controller is not None and (not isinstance(controller, str) or not controller.strip()):
        raise ConfigError(f"'{section}.controller' must be a non-empty string or null.")

    params = _as_dict(raw.get("params", {}), f"{section}.params")
    snapshot_path = raw.get("snapshot_path")
    if snapshot_path is not None and (
        not isinstance(snapshot_path, str) or not snapshot_path.strip()
    ):
        raise ConfigError(f"'{section}.snapshot_path' must be a non-empty string or null.")

    git_ref = raw.get("git_ref")
    if git_ref is not None and (not isinstance(git_ref, str) or not git_ref.strip()):
        raise ConfigError(f"'{section}.git_ref' must be a non-empty string or null.")

    return EntrypointConfig(
        controller=controller.strip() if controller else None,
        params=dict(params),
        snapshot_path=snapshot_path.strip() if snapshot_path else None,
        git_ref=git_ref.strip() if git_ref else None,
        controller_specified=controller_specified,
        params_specified=params_specified,
    )


def _parse_task(raw: dict[str, Any]) -> TaskConfig:
    _check_allowed_keys(raw, {"evaluator", "params"}, "task")
    spec = raw.get("evaluator", "auto")
    params = _as_dict(raw.get("params"), "task.params")
    if not isinstance(spec, str) or (spec not in ("auto", "stability") and ":" not in spec):
        raise ConfigError(
            "task.evaluator must be auto, stability, builtin:balance_bot or an entrypoint."
        )
    if spec in ("auto", "stability") and params:
        raise ConfigError(f"{spec} does not accept task.params.")
    return TaskConfig(spec, params)


def _parse_metrics(raw: dict[str, Any]) -> dict[str, CustomMetric]:
    metrics = {}
    for name, spec in raw.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
            or name
            in (
                *METRIC_KEYS,
                "diverged_count",
                "diverged",
                "custom",
                "peak_tilt_deg",
                "control_power_w",
                "to_dict",
                "get_metric",
            )
        ):
            raise ConfigError(f"Invalid or reserved custom metric name: {name!r}")
        spec = _as_dict(spec, name)
        _check_allowed_keys(spec, {"function", "reduce"}, name)
        fn = spec.get("function")
        reduce = spec.get("reduce", "peak")
        if not isinstance(fn, str) or ":" not in fn or reduce not in ("peak", "final"):
            raise ConfigError(f"{name} needs a function entrypoint and reduce: peak or final.")
        metrics[name] = CustomMetric(fn, reduce)
    return metrics


def _parse_gate(raw: dict[str, Any], metrics: dict[str, CustomMetric]) -> GateConfig:
    _check_allowed_keys(raw, set(METRIC_KEYS) | set(metrics), "gate")
    rules: dict[str, MetricRule] = {}
    for metric_name, rule_raw in raw.items():
        rule_dict = _as_dict(rule_raw, f"gate.{metric_name}")
        _check_allowed_keys(
            rule_dict,
            {"min_abs", "max_abs", "max_drop", "max_delta", "max_ratio"},
            f"gate.{metric_name}",
        )
        rule = MetricRule(
            min_abs=_opt_float(rule_dict, "min_abs", f"gate.{metric_name}"),
            max_abs=_opt_float(rule_dict, "max_abs", f"gate.{metric_name}"),
            max_drop=_opt_float(rule_dict, "max_drop", f"gate.{metric_name}"),
            max_delta=_opt_float(rule_dict, "max_delta", f"gate.{metric_name}"),
            max_ratio=_opt_float(rule_dict, "max_ratio", f"gate.{metric_name}"),
        )
        if metric_name == "success_rate" and any(
            v is not None for v in (rule.max_abs, rule.max_delta, rule.max_ratio)
        ):
            raise ConfigError(
                "'gate.success_rate' is higher-is-better; use 'min_abs' and/or 'max_drop'."
            )
        if metric_name != "success_rate" and any(
            v is not None for v in (rule.min_abs, rule.max_drop)
        ):
            raise ConfigError(
                f"'gate.{metric_name}' is lower-is-better; "
                "use 'max_abs', 'max_delta', or 'max_ratio'."
            )
        if rule.max_ratio is not None and rule.max_ratio <= 0.0:
            raise ConfigError(f"'gate.{metric_name}.max_ratio' must be > 0.")
        for key, value in asdict(rule).items():
            if value is None:
                continue
            if value < 0 or (
                metric_name.endswith("_rate")
                and metric_name in METRIC_KEYS
                and key != "max_ratio"
                and value > 1
            ):
                raise ConfigError(f"Out-of-range gate.{metric_name}.{key}.")
        if rule.is_empty():
            raise ConfigError(f"gate.{metric_name} needs at least one threshold.")
        rules[metric_name] = rule
    return GateConfig(rules=rules)


def _parse_recording(raw: dict[str, Any]) -> RecordingConfig:
    _check_allowed_keys(
        raw,
        {"enabled", "output_dir", "fps", "max_failed_rrds", "prefer_mjcf_tree"},
        "recording",
    )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("'recording.enabled' must be a boolean.")
    output_dir = raw.get("output_dir", "artifacts/rrd")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ConfigError("'recording.output_dir' must be a non-empty string.")
    fps = _req_positive_int(raw, "fps", 25, "recording")
    max_failed = _req_positive_int(raw, "max_failed_rrds", 5, "recording")
    prefer_mjcf_tree = raw.get("prefer_mjcf_tree", True)
    if not isinstance(prefer_mjcf_tree, bool):
        raise ConfigError("'recording.prefer_mjcf_tree' must be a boolean.")
    return RecordingConfig(
        enabled=enabled,
        output_dir=output_dir.strip(),
        fps=fps,
        max_failed_rrds=max_failed,
        prefer_mjcf_tree=prefer_mjcf_tree,
    )


def _parse_report(raw: dict[str, Any]) -> ReportConfig:
    _check_allowed_keys(raw, {"markdown_path", "json_path"}, "report")
    md_path = raw.get("markdown_path", "artifacts/report.md")
    json_path = raw.get("json_path", "artifacts/summary.json")
    if not isinstance(md_path, str) or not md_path.strip():
        raise ConfigError("'report.markdown_path' must be a non-empty string.")
    if not isinstance(json_path, str) or not json_path.strip():
        raise ConfigError("'report.json_path' must be a non-empty string.")
    return ReportConfig(markdown_path=md_path.strip(), json_path=json_path.strip())


def parse_config_dict(raw: dict[str, Any], config_dir: Path) -> RunConfig:
    """Parse and validate a raw config mapping into an immutable RunConfig."""
    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a YAML mapping.")
    _check_allowed_keys(
        raw,
        {
            "schema_version",
            "name",
            "mode",
            "scene",
            "task",
            "metrics",
            "simulation",
            "baseline",
            "candidate",
            "gate",
            "recording",
            "report",
        },
        "root",
    )

    schema_version = raw.get("schema_version", 1)
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ConfigError(f"Unsupported 'schema_version': {schema_version!r} (expected 1).")

    name = raw.get("name", "mujoco-ci")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("'name' must be a non-empty string.")

    mode = raw.get("mode", "dual_entrypoint")
    if mode not in VALID_MODES:
        raise ConfigError(f"Invalid 'mode': {mode!r}. Expected one of {sorted(VALID_MODES)}.")

    if "scene" not in raw:
        raise ConfigError("Required section 'scene' is missing.")

    scene = _parse_scene(_as_dict(raw["scene"], "scene"))
    simulation = _parse_simulation(_as_dict(raw.get("simulation"), "simulation"))
    baseline = _parse_entrypoint(_as_dict(raw.get("baseline"), "baseline"), "baseline")
    candidate = _parse_entrypoint(_as_dict(raw.get("candidate"), "candidate"), "candidate")
    task = _parse_task(_as_dict(raw.get("task"), "task"))
    if task.evaluator == "auto" and any(
        (spec.controller or "").startswith("mujoco_ci.benchmarks.controllers:")
        for spec in (baseline, candidate)
    ):
        task = TaskConfig("builtin:balance_bot")
    metrics = _parse_metrics(_as_dict(raw.get("metrics"), "metrics"))
    gate = _parse_gate(_as_dict(raw.get("gate"), "gate"), metrics)
    if not scene.monitor_attitude and "attitude_instability_rate" in gate.rules:
        raise ConfigError("The attitude gate requires scene.monitor_attitude.")
    recording = _parse_recording(_as_dict(raw.get("recording"), "recording"))
    report = _parse_report(_as_dict(raw.get("report"), "report"))

    hashable_payload = {
        "schema_version": schema_version,
        "name": name.strip(),
        "mode": mode,
        "scene": asdict(scene),
        "task": asdict(task),
        "metrics": {k: asdict(v) for k, v in metrics.items()},
        "simulation": asdict(simulation),
        "baseline": asdict(baseline),
        "candidate": asdict(candidate),
        "gate": {k: asdict(v) for k, v in sorted(gate.rules.items())},
        "recording": asdict(recording),
        "report": asdict(report),
    }
    try:
        digest = hashlib.sha256(
            json.dumps(
                hashable_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Configuration must contain finite JSON values: {exc}") from exc

    return RunConfig(
        schema_version=schema_version,
        name=name.strip(),
        mode=mode,
        scene=scene,
        task=task,
        metrics=metrics,
        simulation=simulation,
        baseline=baseline,
        candidate=candidate,
        gate=gate,
        recording=recording,
        report=report,
        config_dir=config_dir.resolve(),
        config_hash=f"sha256:{digest}",
    )


def load_config(path: str | Path) -> RunConfig:
    """Load and validate a mujoco-ci.yaml file from disk."""
    cfg_path = Path(path).resolve()
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML '{cfg_path}': {exc}") from exc
    from dataclasses import replace

    return replace(parse_config_dict(raw, config_dir=cfg_path.parent), config_file=cfg_path)
