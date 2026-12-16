"""Failure-only Rerun (.rrd) 3D ghost-overlay & telemetry recorder (rerun-sdk >= 0.46)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from mujoco_ci.metrics import Event
from mujoco_ci.runner import EpisodeTrajectory

BASELINE_GHOST_RGBA = [100, 149, 237, 90]
BASELINE_LINE_RGBA = [100, 149, 237, 210]
CANDIDATE_LINE_RGBA = [239, 68, 68, 255]


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    raw = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    if raw:
        return raw.replace("/", "_")
    return f"geom_{geom_id}"


def _geom_rgba_u8(
    model: mujoco.MjModel,
    geom_id: int,
    override: list[int] | None = None,
) -> list[int]:
    if override is not None:
        return override
    rgba = np.clip(np.asarray(model.geom_rgba[geom_id], dtype=np.float64), 0.0, 1.0)
    return [int(round(c * 255.0)) for c in rgba]


def _log_single_geom(
    rec: rr.RecordingStream,
    entity_path: str,
    model: mujoco.MjModel,
    geom_id: int,
    rgba_override: list[int] | None = None,
) -> bool:
    """Log one MuJoCo geom primitive or mesh as a static Rerun archetype."""
    gtype = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    rgba = _geom_rgba_u8(model, geom_id, override=rgba_override)

    if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
        sx = float(size[0]) if size[0] > 0.0 else 5.0
        sy = float(size[1]) if size[1] > 0.0 else 5.0
        rec.log(
            entity_path,
            rr.Boxes3D(
                half_sizes=[[sx, sy, 0.005]],
                centers=[[0.0, 0.0, -0.005]],
                colors=[rgba],
            ),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        rec.log(
            entity_path,
            rr.Boxes3D(half_sizes=[size.tolist()], colors=[rgba]),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = float(size[0])
        rec.log(
            entity_path,
            rr.Ellipsoids3D(half_sizes=[[r, r, r]], colors=[rgba]),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        rec.log(
            entity_path,
            rr.Ellipsoids3D(half_sizes=[size.tolist()], colors=[rgba]),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r = float(size[0])
        half_len = float(size[1])
        # Rerun Capsules3D spans [0, +L] along +Z; MuJoCo capsules are centered [-L/2, +L/2].
        rec.log(
            entity_path,
            rr.Capsules3D(
                lengths=[2.0 * half_len],
                radii=[r],
                translations=[[0.0, 0.0, -half_len]],
                colors=[rgba],
            ),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r = float(size[0])
        half_len = float(size[1])
        rec.log(
            entity_path,
            rr.Cylinders3D(
                lengths=[2.0 * half_len],
                radii=[r],
                centers=[[0.0, 0.0, 0.0]],
                colors=[rgba],
            ),
            static=True,
        )
        return True

    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = int(model.geom_dataid[geom_id])
        if 0 <= mesh_id < model.nmesh:
            v_adr = int(model.mesh_vertadr[mesh_id])
            v_num = int(model.mesh_vertnum[mesh_id])
            f_adr = int(model.mesh_faceadr[mesh_id])
            f_num = int(model.mesh_facenum[mesh_id])
            verts = np.asarray(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float32)
            faces = np.asarray(model.mesh_face[f_adr : f_adr + f_num], dtype=np.uint32)
            rec.log(
                entity_path,
                rr.Mesh3D(
                    vertex_positions=verts,
                    triangle_indices=faces,
                    albedo_factor=rgba,
                ),
                static=True,
            )
            return True

    return False


def _can_use_mjcf_tree(model: mujoco.MjModel, mjcf_path: Path | None) -> bool:
    """Check whether rerun.mjcf.MjcfTree can safely drive Candidate transforms."""
    if mjcf_path is None or not mjcf_path.is_file():
        return False
    if not hasattr(rr, "mjcf") or not hasattr(rr.mjcf, "MjcfTree"):
        return False
    for j in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if not jname:
            return False
    return True


def _try_init_mjcf_tree(
    rec: rr.RecordingStream,
    model: mujoco.MjModel,
    mjcf_path: Path,
) -> list[tuple[object, int, int]] | None:
    """Try loading Candidate via rerun.mjcf.MjcfTree; return joint bindings or None on fallback."""
    try:
        tree = rr.mjcf.MjcfTree.from_file_path(
            mjcf_path,
            entity_path_prefix="world/candidate",
            frame_prefix="candidate/",
            static_transform_entity_path="world/candidate/static_transforms",
        )
        bindings: list[tuple[object, int, int]] = []
        tree_joints = list(tree.joints())
        if len(tree_joints) != model.njnt:
            return None
        for mj_joint in tree_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj_joint.name)
            if jid < 0:
                return None
            qadr = int(model.jnt_qposadr[jid])
            nvals = int(mj_joint.num_values)
            bindings.append((mj_joint, qadr, nvals))
        tree.log_to_recording(rec)
        # Anchor candidate/world frame to Rerun's world entity frame so ghost and candidate align
        rec.log(
            "world/candidate/root_frame",
            rr.Transform3D(
                translation=[0.0, 0.0, 0.0],
                parent_frame="tf#world",
                child_frame="candidate/world",
            ),
            static=True,
        )
        return bindings
    except Exception:
        return None


def _build_default_blueprint(has_baseline: bool) -> rrb.Blueprint:
    title_3d = (
        "3D Replay (Ghost Baseline vs Candidate)" if has_baseline else "3D Replay (Candidate)"
    )
    layout = rrb.Horizontal(
        rrb.Spatial3DView(origin="world", name=title_3d),
        rrb.Vertical(
            rrb.TimeSeriesView(origin="metrics/penetration_m", name="Penetration (m)"),
            rrb.TimeSeriesView(origin="metrics/peak_torque_nm", name="Peak Torque (N·m)"),
            rrb.TimeSeriesView(origin="metrics/peak_force_n", name="Peak Force (N)"),
            rrb.TimeSeriesView(origin="metrics/control_power_w", name="Control Power (W)"),
            rrb.TimeSeriesView(origin="metrics/attitude_tilt_deg", name="Attitude Tilt (deg)"),
        ),
        column_shares=[3, 2],
    )
    return rrb.Blueprint(layout, collapse_panels=True)


def _log_series_styles(rec: rr.RecordingStream, has_baseline: bool) -> None:
    series_roots = (
        "metrics/penetration_m",
        "metrics/peak_torque_nm",
        "metrics/peak_force_n",
        "metrics/control_power_w",
        "metrics/attitude_tilt_deg",
    )
    for root in series_roots:
        rec.log(
            f"{root}/candidate",
            rr.SeriesLines(colors=[CANDIDATE_LINE_RGBA], names=["candidate"]),
            static=True,
        )
        if has_baseline:
            rec.log(
                f"{root}/baseline",
                rr.SeriesLines(colors=[BASELINE_LINE_RGBA], names=["baseline"]),
                static=True,
            )


def _log_telemetry_stream(
    rec: rr.RecordingStream,
    trajectory: EpisodeTrajectory,
    label: str,
) -> None:
    for item in trajectory.telemetry:
        rec.set_time("sim_time", duration=float(item.sim_time_s))
        rec.set_time("step", sequence=int(item.step_idx))
        rec.log(f"metrics/penetration_m/{label}", rr.Scalars(float(item.penetration_m)))
        rec.log(f"metrics/peak_torque_nm/{label}", rr.Scalars(float(item.peak_torque_nm)))
        rec.log(f"metrics/peak_force_n/{label}", rr.Scalars(float(item.peak_force_n)))
        for name, value in item.custom.items():
            rec.log(f"metrics/custom/{name}/{label}", rr.Scalars(value))
        rec.log(f"metrics/control_power_w/{label}", rr.Scalars(float(item.control_power_w)))
        rec.log(f"metrics/attitude_tilt_deg/{label}", rr.Scalars(float(item.attitude_tilt_deg)))


def _log_geom_trajectory(
    rec: rr.RecordingStream,
    trajectory: EpisodeTrajectory,
    entity_prefix: str,
    dynamic_geoms: list[tuple[int, str]],
) -> None:
    for frame in trajectory.frames:
        rec.set_time("sim_time", duration=float(frame.sim_time_s))
        rec.set_time("step", sequence=int(frame.step_idx))
        n_geoms = int(frame.geom_xpos.shape[0])
        for gid, gname in dynamic_geoms:
            if gid >= n_geoms:
                continue
            pos = frame.geom_xpos[gid]
            mat = frame.geom_xmat[gid].reshape(3, 3)
            rec.log(
                f"{entity_prefix}/{gname}",
                rr.Transform3D(translation=pos, mat3x3=mat),
            )


def _log_changed_static_ghost(rec, ghost, candidate, trajectory):
    """Keep previous obstacles visible without covering an unchanged floor."""
    if not trajectory.frames or ghost is candidate:
        return
    first = trajectory.frames[0]
    current = {
        _geom_name(candidate, gid): gid
        for gid in range(candidate.ngeom)
        if int(candidate.geom_bodyid[gid]) == 0
    }
    for gid in range(ghost.ngeom):
        if int(ghost.geom_bodyid[gid]) != 0:
            continue
        name = _geom_name(ghost, gid)
        other = current.get(name)
        if (
            other is not None
            and int(ghost.geom_type[gid]) != mujoco.mjtGeom.mjGEOM_MESH
            and all(
                np.array_equal(getattr(ghost, attr)[gid], getattr(candidate, attr)[other])
                for attr in ("geom_type", "geom_size", "geom_pos", "geom_quat")
            )
        ):
            continue
        path = f"world/baseline/static/{name}"
        if _log_single_geom(rec, path, ghost, gid, BASELINE_GHOST_RGBA):
            rec.log(
                path,
                rr.Transform3D(
                    translation=first.geom_xpos[gid], mat3x3=first.geom_xmat[gid].reshape(3, 3)
                ),
                static=True,
            )


def record_failed_seed_rrd(
    output_path: Path,
    model: mujoco.MjModel,
    seed: int,
    candidate_traj: EpisodeTrajectory,
    baseline_traj: EpisodeTrajectory | None = None,
    *,
    mjcf_path: Path | None = None,
    prefer_mjcf_tree: bool = True,
    baseline_model: mujoco.MjModel | None = None,
    events: dict[str, Event] | None = None,
) -> Path:
    """Write a self-contained Rerun .rrd evidence file for one failed seed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_baseline = baseline_traj is not None

    blueprint = _build_default_blueprint(has_baseline=has_baseline)
    rec = rr.RecordingStream(f"mujoco_ci_seed_{seed}")
    rec.save(str(output_path), default_blueprint=blueprint, write_footer=True)

    try:
        rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        _log_series_styles(rec, has_baseline=has_baseline)

        dynamic_geoms: list[tuple[int, str]] = [
            (gid, _geom_name(model, gid))
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) != 0
        ]

        # Candidate: prefer rerun.mjcf.MjcfTree when eligible, else fallback to Geom reflection
        joint_bindings = None
        if prefer_mjcf_tree and _can_use_mjcf_tree(model, mjcf_path) and mjcf_path is not None:
            joint_bindings = _try_init_mjcf_tree(rec, model, mjcf_path)

        # Rerun skips unbounded planes even if it imported all joints successfully.
        # Supply their display geometry only. Keep the native meshes and materials.
        static_ids = [
            gid
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) == 0
            and (
                joint_bindings is None
                or (
                    int(model.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_PLANE
                    and np.any(model.geom_size[gid, :2] == 0)
                )
            )
        ]
        if static_ids:
            ref_data = mujoco.MjData(model)
            mujoco.mj_fwdPosition(model, ref_data)
            for gid in static_ids:
                ent = f"world/static/{_geom_name(model, gid)}"
                if _log_single_geom(rec, ent, model, gid):
                    rec.log(
                        ent,
                        rr.Transform3D(
                            translation=ref_data.geom_xpos[gid],
                            mat3x3=ref_data.geom_xmat[gid].reshape(3, 3),
                        ),
                        static=True,
                    )

        # Baseline translucent ghost always uses Geom reflection for guaranteed alpha override
        if baseline_traj is not None:
            ghost = baseline_model if baseline_model is not None else model
            _log_changed_static_ghost(rec, ghost, model, baseline_traj)
            logged_base_geoms: list[tuple[int, str]] = []
            for gid in range(ghost.ngeom):
                if int(ghost.geom_bodyid[gid]) == 0:
                    continue
                gname = _geom_name(ghost, gid)
                if _log_single_geom(
                    rec,
                    f"world/baseline/{gname}",
                    ghost,
                    gid,
                    rgba_override=BASELINE_GHOST_RGBA,
                ):
                    logged_base_geoms.append((gid, gname))
            _log_geom_trajectory(rec, baseline_traj, "world/baseline", logged_base_geoms)
            _log_telemetry_stream(rec, baseline_traj, "baseline")

        if joint_bindings is not None:
            for frame in candidate_traj.frames:
                rec.set_time("sim_time", duration=float(frame.sim_time_s))
                rec.set_time("step", sequence=int(frame.step_idx))
                for mj_joint, qadr, nvals in joint_bindings:
                    q_slice = frame.qpos[qadr : qadr + nvals]
                    tf = mj_joint.compute_transform(q_slice, clamp=False)  # type: ignore[attr-defined]
                    rec.log(f"world/candidate/joints/{mj_joint.name}", tf)  # type: ignore[attr-defined]
        else:
            logged_cand_geoms: list[tuple[int, str]] = []
            for gid, gname in dynamic_geoms:
                if _log_single_geom(rec, f"world/candidate/{gname}", model, gid):
                    logged_cand_geoms.append((gid, gname))
            _log_geom_trajectory(rec, candidate_traj, "world/candidate", logged_cand_geoms)

        _log_telemetry_stream(rec, candidate_traj, "candidate")
        for name, event in (events or {}).items():
            rec.set_time("sim_time", duration=event.time_s)
            rec.set_time("step", sequence=event.step)
            rec.log("events/candidate", rr.TextLog(f"{name} {event.source}".strip()))
        rec.flush()
    finally:
        rec.disconnect()

    return output_path
