"""Open seed 0 in a new Rerun viewer with a focused camera and task error plot."""

import argparse
import socket
from pathlib import Path
from uuid import uuid4

import mujoco
import rerun as rr

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
RECORDING = ARTIFACTS / "panda/rrd/seed_0.rrd"
SCENE = ARTIFACTS / "menagerie/franka_emika_panda/scene.xml"


def preview(viewer: rr.Viewer, *, vertical: bool = False) -> None:
    """Use only the recorded meshes, transforms and custom metric. Leave the file intact."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    viewer.open(str(RECORDING))
    viewer.get_blueprint()  # Wait for the embedded layout to finish loading.
    world, plot, root = f"view/{uuid4()}", f"view/{uuid4()}", str(uuid4())
    # The pinned Panda uses group 2 for visual meshes. Draw the shared base only once.
    base_id = model.body("link0").id
    contents = [r"+ /world/candidate/panda\ scene/visual_geometries/**"]
    contents += [
        f"+ /world/baseline/geom_{i}"
        for i in range(model.ngeom)
        if model.geom_group[i] == 2 and model.geom_bodyid[i] != base_id
    ]
    metric = "metrics/custom/joint_error_deg"
    layout = {
        "/viewport": {"ViewportBlueprint": {"root_container": root}},
        f"/container/{root}": {
            "ContainerBlueprint": {
                "container_kind": "Vertical" if vertical else "Horizontal",
                ("row_shares" if vertical else "col_shares"): [1.32, 1.0],
                "contents": [world, plot],
            }
        },
        "/blueprint_panel": {"PanelBlueprint": {"state": "Collapsed"}},
        "/selection_panel": {"PanelBlueprint": {"state": "Collapsed"}},
        "/top_panel": {"PanelBlueprint": {"state": "Hidden"}},
        "/time_panel": {
            "TimePanelBlueprint": {
                "state": "Collapsed",
                "timeline": "sim_time",
                "playback_speed": 0.5,
                "loop_mode": "All",
            }
        },
        f"/{world}": {
            "ViewBlueprint": {
                "class_identifier": "3D",
                "space_origin": "/world",
                "display_name": "Franka Panda  ·  Seed 0",
            }
        },
        f"/{world}/ViewContents": {"ViewContents": {"query": contents}},
        f"/{world}/Background": {"Background": {"kind": "SolidColor", "color": "#0e131c"}},
        f"/{world}/EyeControls3D": {
            "EyeControls3D": {
                "position": [0.572, 0.740, 1.125],
                "look_target": [0.23, 0.17, 0.46],
                "eye_up": [0, 0, 1],
            }
        },
        f"/{world}/LineGrid3D": {
            "LineGrid3D": {
                "visible": True,
                "spacing": 0.12,
                "stroke_width": 0.55,
                "color": "#2a384a",
            }
        },
        f"/{plot}": {
            "ViewBlueprint": {
                "class_identifier": "TimeSeries",
                "space_origin": f"/{metric}",
                "display_name": "Joint 1 error (°)  ·  Target 70°",
            }
        },
        f"/{plot}/ViewContents": {"ViewContents": {"query": "$origin/**"}},
        f"/{plot}/ScalarAxis": {"ScalarAxis": {"range": [-3, 80]}},
        f"/{plot}/TimeAxis": {
            "TimeAxis": {
                "link": "Independent",
                "view_range": {
                    "start": {"Absolute": -75_000_000},
                    "end": {"Absolute": 2_120_000_000},
                },
            }
        },
        f"/{plot}/PlotLegend": {"PlotLegend": {"corner": "RightTop"}},
    }
    for name, color in (("Baseline", "#69a4ff"), ("Candidate", "#f5f7fb")):
        path = f"/{plot}/ViewContents/overrides/{metric}/{name.lower()}/visualizers"
        uid = str(uuid4())
        layout[path] = {"ActiveVisualizers": {"instruction_ids": uid}}
        layout[f"{path}/{uid}"] = {
            "SeriesLines": {"colors": color, "names": name, "widths": 2.5},
            "VisualizerInstruction": {"visualizer_type": "SeriesLines"},
        }
    viewer.set_blueprint(layout, of="recording")
    viewer.set_time("sim_time", duration=0.0, play_state="playing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vertical", action="store_true", help="Stack the views for a narrow window."
    )
    args = parser.parse_args()
    if not RECORDING.is_file() or not SCENE.is_file():
        raise SystemExit("Run the Panda example first. See examples/panda/README.md.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    viewer = rr.Viewer.spawn(
        port=port,
        extra_args=[
            "--bind",
            "127.0.0.1",
            "--window-size",
            "440x580" if args.vertical else "960x440",
        ],
    )
    preview(viewer, vertical=args.vertical)
