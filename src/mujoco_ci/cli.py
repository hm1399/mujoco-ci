"""Command-line interface for mujoco-ci."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from mujoco_ci import __version__
from mujoco_ci.config import ConfigError, RunConfig, load_config
from mujoco_ci.gate import EXIT_ERROR, EXIT_PASS, evaluate_gate
from mujoco_ci.profiles import PROFILES, init_config
from mujoco_ci.provenance import check_compatible, describe
from mujoco_ci.report import (
    build_summary_payload,
    read_snapshot,
    render_markdown_report,
    save_baseline_snapshot,
    write_reports,
)
from mujoco_ci.runner import BatchRunResult, load_model, run_batch
from mujoco_ci.worktree import run_baseline_in_worktree


def execute_run(
    config: RunConfig,
    *,
    baseline_json: Path | None = None,
    baseline_ref: str | None = None,
    save_baseline: Path | None = None,
    output_dir: Path | None = None,
    no_record: bool = False,
) -> int:
    """Execute one full regression gate run and write reports + failure-only .rrd files."""
    if baseline_json is not None and baseline_ref is not None:
        raise ConfigError("Cannot specify both --baseline-json and --baseline-ref in the same run.")

    cleaned_ref: str | None = None
    if baseline_ref is not None:
        cleaned_ref = baseline_ref.strip()
        if not cleaned_ref:
            raise ConfigError("'--baseline-ref' must be a non-empty git ref.")

    if cleaned_ref is not None:
        effective_mode = "git_worktree"
    elif baseline_json is not None:
        effective_mode = "baseline_json"
    else:
        effective_mode = config.mode

    effective_baseline = (
        replace(config.baseline, git_ref=cleaned_ref)
        if cleaned_ref is not None
        else config.baseline
    )
    effective_config = replace(config, mode=effective_mode, baseline=effective_baseline)

    mjcf_path = effective_config.resolve_mjcf_path()
    model = load_model(mjcf_path)

    if output_dir is not None:
        base_out = output_dir.resolve()
        markdown_path = base_out / "report.md"
        json_path = base_out / "summary.json"
        rrd_dir = base_out / "rrd"
    else:
        markdown_path = effective_config.resolve_path(effective_config.report.markdown_path)
        json_path = effective_config.resolve_path(effective_config.report.json_path)
        rrd_dir = effective_config.resolve_path(effective_config.recording.output_dir)

    inputs = [p for p in (effective_config.config_file, mjcf_path) if p]
    snap_path = None
    if effective_mode == "baseline_json":
        snap_path = baseline_json
        if snap_path is None and config.baseline.snapshot_path:
            snap_path = config.resolve_path(config.baseline.snapshot_path)
        if snap_path:
            inputs.append(snap_path)
    outputs = [markdown_path, json_path] + ([save_baseline] if save_baseline else [])
    for i, path in enumerate(outputs):
        for other in inputs + outputs[:i]:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                raise ConfigError(f"Output path would overwrite an input or another output: {path}")
    requested = effective_config.recording.enabled and not no_record
    should_record = requested and find_spec("rerun") is not None
    recording_note = ""
    candidate_info = describe(
        effective_config, model, config.candidate.controller, config.candidate.params
    )
    baseline_info = None

    baseline_batch: BatchRunResult | None = None
    baseline_agg = None
    baseline_episodes = None

    if effective_mode == "dual_entrypoint":
        base_model = load_model(mjcf_path)
        baseline_info = describe(
            effective_config, base_model, config.baseline.controller, config.baseline.params
        )
        baseline_batch = run_batch(
            model=base_model,
            config=effective_config,
            controller_spec=effective_config.baseline.controller,
            controller_params=effective_config.baseline.params,
            capture_trajectories=should_record,
        )
        baseline_agg = baseline_batch.aggregate
        baseline_episodes = baseline_batch.episodes
    elif effective_mode == "baseline_json":
        if snap_path is not None:
            baseline_agg, baseline_episodes, baseline_info = read_snapshot(
                snap_path, candidate_info["comparison"]
            )
        elif save_baseline is None:
            raise ConfigError(
                "Mode 'baseline_json' requires --baseline-json, baseline.snapshot_path, "
                "or --save-baseline to initialize a snapshot."
            )
    elif effective_mode == "git_worktree":
        git_ref = effective_config.baseline.git_ref
        if not git_ref:
            raise ConfigError("Mode 'git_worktree' requires --baseline-ref or baseline.git_ref.")
        baseline_batch = run_baseline_in_worktree(
            config=effective_config,
            git_ref=git_ref,
            capture_trajectories=should_record,
        )
        baseline_agg = baseline_batch.aggregate
        baseline_episodes = baseline_batch.episodes

        baseline_info = baseline_batch.provenance
        check_compatible(candidate_info["comparison"], baseline_info["comparison"])
    if baseline_agg and baseline_agg.diverged_count:
        raise ConfigError("Baseline simulation diverged. Select a valid reference.")
    candidate_batch = run_batch(
        model=model,
        config=effective_config,
        controller_spec=effective_config.candidate.controller,
        controller_params=effective_config.candidate.params,
        capture_trajectories=should_record,
        baseline=baseline_agg,
    )

    gate_result = evaluate_gate(
        gate_config=effective_config.gate,
        candidate_agg=candidate_batch.aggregate,
        candidate_episodes=list(candidate_batch.episodes),
        baseline_agg=baseline_agg,
        baseline_episodes=list(baseline_episodes) if baseline_episodes is not None else None,
    )

    # Record .rrd ONLY for failed/regressed seeds; passing runs emit zero .rrd files.
    rrd_files: list[Path] = []
    if requested and not should_record and not gate_result.passed:
        recording_note = "No replay written. Install mujoco-ci[rerun] to enable .rrd files."
        print(f"[mujoco-ci] {recording_note}", file=sys.stderr)
    if should_record and not gate_result.passed and gate_result.failed_seeds:
        from mujoco_ci.recorder import record_failed_seed_rrd

        for seed in gate_result.failed_seeds[: effective_config.recording.max_failed_rrds]:
            cand_traj = candidate_batch.trajectories.get(seed)
            if cand_traj is None:
                continue
            base_traj = (
                baseline_batch.trajectories.get(seed) if baseline_batch is not None else None
            )
            rrd_path = rrd_dir / f"seed_{seed}.rrd"
            record_failed_seed_rrd(
                output_path=rrd_path,
                model=model,
                seed=seed,
                candidate_traj=cand_traj,
                baseline_traj=base_traj,
                baseline_model=baseline_batch.model if baseline_batch else None,
                events=next(ep.events for ep in candidate_batch.episodes if ep.seed == seed),
                mjcf_path=mjcf_path,
                prefer_mjcf_tree=effective_config.recording.prefer_mjcf_tree,
            )
            rrd_files.append(rrd_path)

    markdown_text = render_markdown_report(
        effective_config,
        gate_result,
        rrd_files,
        candidate_episodes=candidate_batch.episodes,
        baseline_episodes=baseline_episodes or (),
        candidate_info=candidate_info,
        baseline_info=baseline_info,
        recording_note=recording_note,
    )
    summary_payload = build_summary_payload(
        config=effective_config,
        gate_result=gate_result,
        candidate_agg=candidate_batch.aggregate,
        candidate_episodes=candidate_batch.episodes,
        baseline_agg=baseline_agg,
        baseline_episodes=baseline_episodes,
        markdown_path=markdown_path,
        rrd_files=rrd_files,
        candidate_info=candidate_info,
        baseline_info=baseline_info,
        recording_note=recording_note,
    )
    write_reports(markdown_path, json_path, markdown_text, summary_payload)

    if save_baseline is not None and gate_result.passed:
        save_baseline_snapshot(
            save_baseline.resolve(),
            effective_config,
            candidate_batch.aggregate,
            candidate_batch.episodes,
            candidate_info=candidate_info,
        )
    status = "PASSED" if gate_result.passed else "FAILED"
    if summary_payload["monitor_only"]:
        status = "MONITOR ONLY"
    print(f"[mujoco-ci] {effective_config.name}: {status} (exit={gate_result.exit_code})")
    print(f"[mujoco-ci] Report: {markdown_path} | Summary: {json_path}")
    if rrd_files:
        paths = [str(p) for p in rrd_files]
        print(f"[mujoco-ci] Failure .rrd evidence ({len(rrd_files)}): {paths}")

    return gate_result.exit_code


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mujoco-ci",
        description="Headless MuJoCo CI Regression Gate & Rerun (.rrd) 3D Failure Evidence CLI",
    )
    parser.add_argument("--version", action="version", version=f"mujoco-ci {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)
    init_p = subparsers.add_parser(
        "init", help="Write an editable config for an existing MJCF scene."
    )
    init_p.add_argument("--scene", required=True, help="Local XML file or builtin:balance_bot")
    init_p.add_argument("--profile", choices=PROFILES, default="model-stability")
    init_p.add_argument("--controller", help="Controller entrypoint relative to the new config")
    init_p.add_argument("--attitude-body", help="Opt in to tilt measurements for this body")
    init_p.add_argument("--evaluator", help="Task entrypoint or builtin:balance_bot")
    init_p.add_argument("--output", "-o", type=Path, default=Path("mujoco-ci.yaml"))

    run_p = subparsers.add_parser("run", help="Run MuJoCo CI regression gate from a YAML config.")
    run_p.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("mujoco-ci.yaml"),
        help="Path to mujoco-ci.yaml (default: mujoco-ci.yaml).",
    )
    run_p.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Override Mode B baseline snapshot JSON path.",
    )
    run_p.add_argument(
        "--pr-base",
        help="PR base SHA to use when there is no explicit baseline.",
    )
    run_p.add_argument(
        "--baseline-ref",
        type=str,
        default=None,
        help="Git ref (branch, tag, or commit SHA) for Mode C git worktree baseline comparison.",
    )
    run_p.add_argument(
        "--save-baseline",
        type=Path,
        default=None,
        help="Save candidate metrics as a reusable baseline JSON snapshot.",
    )
    run_p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output root directory for report.md, summary.json, and rrd/.",
    )
    run_p.add_argument(
        "--no-record",
        action="store_true",
        help="Disable failure .rrd recording for this run.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return EXIT_PASS if code == 0 else EXIT_ERROR

    if args.command == "init":
        try:
            init_config(
                args.scene,
                args.profile,
                args.output,
                args.controller,
                args.attitude_body,
                args.evaluator,
            )
        except (OSError, ConfigError) as exc:
            print(f"[mujoco-ci] {exc}", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_PASS
    if args.command == "run":
        try:
            config = load_config(args.config)
            auto_ref = None
            if (
                args.pr_base
                and not args.baseline_json
                and not args.save_baseline
                and config.mode != "baseline_json"
                and not config.baseline.git_ref
            ):
                auto_ref = args.pr_base
            return execute_run(
                config,
                baseline_json=args.baseline_json,
                baseline_ref=args.baseline_ref if args.baseline_ref is not None else auto_ref,
                save_baseline=args.save_baseline,
                output_dir=args.output_dir,
                no_record=args.no_record,
            )
        except ConfigError as exc:
            print(f"[mujoco-ci] Config/Runtime Error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        except Exception as exc:
            print(f"[mujoco-ci] Unexpected Error: {exc}", file=sys.stderr)
            return EXIT_ERROR

    return EXIT_ERROR


def _cli_entry() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())
