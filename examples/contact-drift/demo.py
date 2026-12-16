"""Run the installed mujoco-ci against an isolated, two-version MJCF example."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for both reports and replays.")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cli = Path(sys.executable).with_name("mujoco-ci")
    viewer = cli.with_name("rerun")
    if not cli.is_file() or not viewer.is_file() or not shutil.which("git"):
        parser.error("Use Python from an environment with mujoco-ci, rerun and Git available.")
    if args.output:
        output = args.output.resolve()
        if output.exists():
            parser.error("Use a new output directory so old replays cannot mix with this run.")
        output.mkdir(parents=True)
    else:
        output = Path(tempfile.mkdtemp(dir=Path.cwd(), prefix="contact-result-"))
    with tempfile.TemporaryDirectory(prefix="contact-model-") as tmp:
        project = Path(tmp)
        model = project / "drop.xml"
        for filename in ("drop.xml", "mujoco-ci.yaml"):
            shutil.copyfile(here / filename, project / filename)

        def git(*cmd: str) -> None:
            subprocess.run(["git", *cmd], check=True, cwd=project)

        git("init", "-q")
        git("add", "drop.xml", "mujoco-ci.yaml")
        git(
            "-c",
            "user.name=Contact demo",
            "-c",
            "user.email=demo@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Reference contact settings",
        )

        def compare(label: str, expected: int) -> dict:
            folder = output / label
            result = subprocess.run(
                [str(cli), "run", "--baseline-ref", "HEAD", "--output-dir", str(folder)],
                cwd=project,
            )
            if result.returncode != expected:
                raise RuntimeError(f"{label} returned {result.returncode}, expected {expected}")
            return json.loads((folder / "summary.json").read_text(encoding="utf-8"))

        same = compare("unchanged", 0)
        if same["artifacts"]["rrd_files"] or list((output / "unchanged").rglob("*.rrd")):
            raise RuntimeError("Unexpected replay for the unchanged model")
        xml = model.read_text(encoding="utf-8")
        if xml.count('solref="0.02 1"') != 1:
            raise RuntimeError("The reference model must contain the original solref value")
        model.write_text(xml.replace('solref="0.02 1"', 'solref="0.04 1"'), encoding="utf-8")
        changed = compare("changed", 1)

    failures = [c["metric"] for c in changed["gate_checks"] if not c["passed"]]
    if failures != ["max_penetration_m"]:
        raise RuntimeError(f"Unexpected failure list {failures}")
    base = changed["baseline"]["aggregate"]
    cand = changed["candidate"]["aggregate"]
    before = 1000 * base["max_penetration_m"]
    after = 1000 * cand["max_penetration_m"]
    if not (before < after < 20 and after - before > 3):
        raise RuntimeError("Expected only the relative penetration threshold to fail")
    if base["success_rate"] != 1.0 or cand["success_rate"] != 1.0:
        raise RuntimeError("Expected all zero-input episodes to finish in both versions")
    files = changed["artifacts"]["rrd_files"]
    if len(files) != 5 or set(changed["failed_seeds"]) != set(range(5)):
        raise RuntimeError("Expected five flagged seeds with five recordings")
    subprocess.run([str(viewer), "rrd", "verify", *files], check=True)
    worst = max(changed["candidate"]["episodes"], key=lambda row: row["max_penetration_m"])
    print(f"Expected regression. Peak {before:.2f} → {after:.2f} mm (+{after - before:.2f} mm).")
    print(f"Report   {output / 'changed/report.md'}")
    print(f"Replay   {output / 'changed/rrd' / ('seed_' + str(worst['seed']) + '.rrd')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
