"""Mode C: isolated git worktree cross-branch/commit baseline execution."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mujoco_ci.config import (
    ConfigError,
    RunConfig,
    load_config,
    parse_config_dict,
)
from mujoco_ci.metrics import AggregateMetrics, EpisodeMetrics, StepTelemetry
from mujoco_ci.provenance import describe
from mujoco_ci.runner import (
    BatchRunResult,
    EpisodeTrajectory,
    TrajectoryFrame,
    load_model,
    run_batch,
)


def _run_git(repo_dir: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ConfigError(
            "Git executable not found in PATH; required for git_worktree mode."
        ) from exc


def resolve_git_repo_root(start_dir: Path) -> Path:
    """Locate the enclosing git repository root for start_dir."""
    proc = _run_git(start_dir, ["rev-parse", "--show-toplevel"])
    if proc.returncode != 0 or not proc.stdout.strip():
        detail = proc.stderr.strip() or "not inside a git repository"
        raise ConfigError(
            f"Mode 'git_worktree' requires '{start_dir}' to be inside a git repository ({detail})."
        )
    return Path(proc.stdout.strip()).resolve()


def resolve_git_commit(repo_root: Path, git_ref: str) -> str:
    """Verify git_ref resolves to a commit in repo_root and return its full SHA."""
    ref = git_ref.strip()
    if not ref or ref.startswith("-"):
        raise ConfigError(f"Invalid baseline git ref: {git_ref!r}.")

    proc = _run_git(repo_root, ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ConfigError(
            f"Baseline git ref '{ref}' could not be resolved in repository '{repo_root}'. "
            "Ensure the ref exists locally (in GitHub Actions, set actions/checkout with "
            "'fetch-depth: 0' or fetch the target branch before running mujoco-ci)."
        )
    return proc.stdout.strip()


def _resolve_baseline_controller_and_params(
    config: RunConfig,
) -> tuple[str | None, dict[str, Any]]:
    """Determine baseline controller & params for git_worktree mode.

    When baseline.controller is omitted in YAML, inherit candidate.controller so users can
    simply edit a policy file in place and compare against a base git ref.
    When baseline.controller is explicitly set (including explicit `null`), honor it.
    """
    if config.baseline.controller_specified:
        return config.baseline.controller, dict(config.baseline.params)

    params = (
        dict(config.baseline.params)
        if config.baseline.params_specified
        else dict(config.candidate.params)
    )
    return config.candidate.controller, params


def _remap_path_to_worktree(
    raw_path: str,
    config_dir: Path,
    repo_root: Path,
    wt_dir: Path,
    wt_config_dir: Path,
) -> str:
    if raw_path.startswith("builtin:"):
        return raw_path
    path_obj = Path(raw_path)
    resolved = path_obj.resolve() if path_obj.is_absolute() else (config_dir / path_obj).resolve()
    try:
        rel = resolved.relative_to(repo_root)
        return str((wt_dir / rel).resolve())
    except ValueError:
        if path_obj.is_absolute():
            return str(resolved)
        return str((wt_config_dir / path_obj).resolve())


def _remap_controller_spec_to_worktree(
    spec: str | None,
    config_dir: Path,
    repo_root: Path,
    wt_dir: Path,
    wt_config_dir: Path,
) -> str | None:
    if spec is None or ":" not in spec:
        return spec
    module_or_path, attr_name = spec.rsplit(":", 1)
    module_or_path = module_or_path.strip()
    attr_name = attr_name.strip()
    if module_or_path.endswith(".py") or "/" in module_or_path or "\\" in module_or_path:
        mapped = _remap_path_to_worktree(
            module_or_path,
            config_dir=config_dir,
            repo_root=repo_root,
            wt_dir=wt_dir,
            wt_config_dir=wt_config_dir,
        )
        return f"{mapped}:{attr_name}"
    return f"{module_or_path}:{attr_name}"


def _build_worker_env(wt_dir: Path, wt_config_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    # Always run the installed comparison engine. The policy and model come
    # from the detached tree. Never fall through to a caller's PYTHONPATH.
    entries = [Path(__file__).resolve().parents[1], wt_config_dir, wt_dir, wt_dir / "src"]
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in dict.fromkeys(entries) if p.is_dir())
    return env


def _serialize_batch_result(result: BatchRunResult, response_dir: Path) -> None:
    response_dir.mkdir(parents=True, exist_ok=True)
    trajectories_meta: dict[str, Any] = {}

    for seed, traj in result.trajectories.items():
        npz_name: str | None = None
        if traj.frames:
            npz_name = f"traj_seed_{seed}.npz"
            npz_path = response_dir / npz_name
            step_idx = np.asarray([f.step_idx for f in traj.frames], dtype=np.int64)
            sim_time_s = np.asarray([f.sim_time_s for f in traj.frames], dtype=np.float64)
            qpos = np.stack([f.qpos for f in traj.frames], axis=0).astype(np.float64, copy=False)
            geom_xpos = np.stack([f.geom_xpos for f in traj.frames], axis=0).astype(
                np.float64, copy=False
            )
            geom_xmat = np.stack([f.geom_xmat for f in traj.frames], axis=0).astype(
                np.float64, copy=False
            )
            np.savez_compressed(
                npz_path,
                step_idx=step_idx,
                sim_time_s=sim_time_s,
                qpos=qpos,
                geom_xpos=geom_xpos,
                geom_xmat=geom_xmat,
            )

        trajectories_meta[str(seed)] = {
            "npz_file": npz_name,
            "telemetry": [asdict(t) for t in traj.telemetry],
        }

    if result.trajectories and result.model is not None:
        mujoco.mj_saveModel(result.model, str(response_dir / "baseline.mjb"))
    payload = {
        "status": "ok",
        "provenance": result.provenance,
        "aggregate": result.aggregate.to_dict(),
        "episodes": [ep.to_dict() for ep in result.episodes],
        "trajectories": trajectories_meta,
    }
    (response_dir / "result.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _deserialize_batch_result(response_dir: Path) -> BatchRunResult:
    result_path = response_dir / "result.json"
    if not result_path.is_file():
        raise ConfigError(f"Worktree baseline worker did not produce '{result_path}'.")

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if payload.get("status") != "ok":
        msg = payload.get("message", "Unknown worktree baseline error.")
        raise ConfigError(str(msg))

    aggregate = AggregateMetrics.from_dict(payload["aggregate"])
    episodes = tuple(EpisodeMetrics.from_dict(ep) for ep in payload["episodes"])

    trajectories: dict[int, EpisodeTrajectory] = {}
    for seed_str, meta in payload.get("trajectories", {}).items():
        seed = int(seed_str)
        frames: list[TrajectoryFrame] = []
        npz_name = meta.get("npz_file")
        if npz_name:
            npz_path = response_dir / npz_name
            with np.load(npz_path) as data:
                step_idx_arr = data["step_idx"]
                sim_time_arr = data["sim_time_s"]
                qpos_arr = data["qpos"]
                geom_xpos_arr = data["geom_xpos"]
                geom_xmat_arr = data["geom_xmat"]
                for idx in range(len(step_idx_arr)):
                    frames.append(
                        TrajectoryFrame(
                            step_idx=int(step_idx_arr[idx]),
                            sim_time_s=float(sim_time_arr[idx]),
                            qpos=np.array(qpos_arr[idx], dtype=np.float64, copy=True),
                            geom_xpos=np.array(geom_xpos_arr[idx], dtype=np.float64, copy=True),
                            geom_xmat=np.array(geom_xmat_arr[idx], dtype=np.float64, copy=True),
                        )
                    )
        telemetry = tuple(
            StepTelemetry(
                step_idx=int(item["step_idx"]),
                sim_time_s=float(item["sim_time_s"]),
                penetration_m=float(item["penetration_m"]),
                peak_torque_nm=float(item["peak_torque_nm"]),
                control_power_w=float(item["control_power_w"]),
                attitude_tilt_deg=float(item["attitude_tilt_deg"]),
                peak_force_n=float(item["peak_force_n"]),
                custom=item.get("custom", {}),
            )
            for item in meta.get("telemetry", [])
        )
        trajectories[seed] = EpisodeTrajectory(
            seed=seed,
            frames=tuple(frames),
            telemetry=telemetry,
        )

    return BatchRunResult(
        episodes=episodes,
        aggregate=aggregate,
        trajectories=trajectories,
        model=mujoco.MjModel.from_binary_path(str(response_dir / "baseline.mjb"))
        if trajectories
        else None,
        provenance=payload["provenance"],
    )


def run_baseline_in_worktree(
    config: RunConfig,
    git_ref: str,
    *,
    capture_trajectories: bool = False,
) -> BatchRunResult:
    """Checkout git_ref in a temporary detached worktree and execute baseline in a subprocess."""
    repo_root = resolve_git_repo_root(config.config_dir)
    commit_sha = resolve_git_commit(repo_root, git_ref)

    try:
        config_rel_dir = config.config_dir.resolve().relative_to(repo_root)
    except ValueError:
        config_rel_dir = Path(".")

    wt_parent = Path(tempfile.mkdtemp(prefix="mujoco-ci-wt-"))
    wt_dir = wt_parent / "checkout"
    ipc_dir = wt_parent / "ipc"
    request_path = ipc_dir / "request.json"
    response_dir = ipc_dir / "response"
    worktree_added = False

    try:
        add_proc = _run_git(
            repo_root,
            ["worktree", "add", "--detach", str(wt_dir), commit_sha],
        )
        if add_proc.returncode != 0:
            err = add_proc.stderr.strip() or add_proc.stdout.strip()
            raise ConfigError(
                f"Failed to create git worktree for '{git_ref}' ({commit_sha[:12]}): {err}"
            )
        worktree_added = True

        wt_config_dir = (wt_dir / config_rel_dir).resolve()
        mapped_mjcf = _remap_path_to_worktree(
            config.scene.mjcf,
            config_dir=config.config_dir,
            repo_root=repo_root,
            wt_dir=wt_dir,
            wt_config_dir=wt_config_dir,
        )

        ctrl_spec, ctrl_params = _resolve_baseline_controller_and_params(config)
        params_source = "explicit"
        if not config.baseline.controller_specified:
            previous = wt_config_dir / config.config_file.name if config.config_file else None
            if previous is not None and previous.is_file():
                old = load_config(previous)
                # Omitted controllers in an existing base YAML mean zero input.
                ctrl_spec = old.candidate.controller
                if not config.baseline.params_specified:
                    ctrl_params = old.candidate.params
                    params_source = "base config"
            elif not config.baseline.params_specified:
                if ctrl_spec is not None:
                    raise ConfigError(
                        f"No matching policy config at {git_ref!r}. Restore the original YAML "
                        "path or specify baseline.controller or baseline.params explicitly "
                        "(use baseline.params: {} for controller defaults)."
                    )
                params_source = "zero input"
        mapped_ctrl = _remap_controller_spec_to_worktree(
            ctrl_spec,
            config_dir=config.config_dir,
            repo_root=repo_root,
            wt_dir=wt_dir,
            wt_config_dir=wt_config_dir,
        )

        ipc_dir.mkdir(parents=True, exist_ok=True)
        request_payload = {
            "commit_sha": commit_sha,
            "source": params_source,
            "original_controller": ctrl_spec,
            "config_dir": str(wt_config_dir if wt_config_dir.is_dir() else wt_dir),
            "capture_trajectories": capture_trajectories,
            "config": {
                "name": config.name,
                "scene": {**asdict(config.scene), "mjcf": mapped_mjcf},
                "simulation": asdict(config.simulation),
                "task": asdict(config.task),
                "metrics": {k: asdict(v) for k, v in config.metrics.items()},
                "gate": {name: asdict(rule) for name, rule in config.gate.rules.items()},
                "candidate": {"controller": mapped_ctrl, "params": ctrl_params},
                "recording": {"fps": config.recording.fps},
            },
        }
        request_path.write_text(json.dumps(request_payload, indent=2) + "\n", encoding="utf-8")

        worker_cwd = wt_config_dir if wt_config_dir.is_dir() else wt_dir
        worker_env = _build_worker_env(wt_dir=wt_dir, wt_config_dir=wt_config_dir)
        worker_proc = subprocess.run(
            [
                sys.executable,
                "-P",
                "-m",
                "mujoco_ci.worktree",
                str(request_path),
                str(response_dir),
            ],
            cwd=str(worker_cwd),
            env=worker_env,
            capture_output=True,
            text=True,
            check=False,
        )

        result_path = response_dir / "result.json"
        if worker_proc.returncode != 0:
            if result_path.is_file():
                err_data = json.loads(result_path.read_text(encoding="utf-8"))
                err_msg = err_data.get("message") or worker_proc.stderr.strip()
            else:
                err_msg = worker_proc.stderr.strip() or worker_proc.stdout.strip()
            raise ConfigError(
                f"Baseline run in git worktree '{git_ref}' ({commit_sha[:12]}) failed: {err_msg}"
            )

        return _deserialize_batch_result(response_dir)
    finally:
        if worktree_added or wt_dir.exists():
            _run_git(repo_root, ["worktree", "remove", "--force", str(wt_dir)])
        shutil.rmtree(wt_parent, ignore_errors=True)


def _run_worker_main(request_path: Path, response_dir: Path) -> int:
    response_dir.mkdir(parents=True, exist_ok=True)
    try:
        req = json.loads(request_path.read_text(encoding="utf-8"))
        cfg = parse_config_dict(req["config"], Path(req["config_dir"]))
        model = load_model(cfg.resolve_mjcf_path())
        spec = cfg.candidate.controller
        params = cfg.candidate.params
        metadata = describe(cfg, model, spec, params, commit=req["commit_sha"])
        metadata.update(entrypoint=req["original_controller"], params_source=req["source"])
        result = run_batch(
            model, cfg, spec, params, capture_trajectories=req["capture_trajectories"]
        )
        _serialize_batch_result(replace(result, provenance=metadata), response_dir)
        return 0
    except Exception as exc:
        err_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        (response_dir / "result.json").write_text(
            json.dumps(err_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[mujoco-ci worktree worker] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python -m mujoco_ci.worktree <request.json> <response_dir>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    raise SystemExit(_run_worker_main(Path(sys.argv[1]), Path(sys.argv[2])))
