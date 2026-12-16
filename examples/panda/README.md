# Reproduce the Panda replay

The first joint of a simulated Franka Panda must settle at 70°. Both controllers use a 1.2 s sweep from the same starting pose. One commands 70° and the other stops at 20°. The [task evaluator](sweep.py) checks the measured joint angle and speed independently of either command.

## Run the comparison

Start at the **mujoco-ci repository root** with Git, Python 3.12 and [uv](https://docs.astral.sh/uv/). The following sparse checkout downloads the [Panda model](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) from Google DeepMind's MuJoCo Menagerie at a fixed revision. This example keeps the model under the ignored `artifacts/` directory. The model has its own [Apache-2.0 license](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda/LICENSE).

```bash
uv sync --frozen --dev
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git artifacts/menagerie
git -C artifacts/menagerie sparse-checkout set --cone franka_emika_panda
git -C artifacts/menagerie checkout --detach c78175e250ba36b0c131b8886bdce64eb77bb22a
```

Run the [two controllers](mujoco-ci.yaml) against the same target. The candidate deliberately stops short.

```bash
uv run --frozen mujoco-ci run -c examples/panda/mujoco-ci.yaml --output-dir artifacts/panda
```

**Expect `FAILED (exit=1)`.** All five baseline runs reach the target. All five candidates time out with about 50° of error. See `artifacts/panda/report.md` for the comparison and `artifacts/panda/summary.json` for the per-seed measurements. Exit 2 signals a configuration or runtime error.

Rerun may print `Skipped infinite planes` when importing the scene. The recorder adds a finite floor for display. The comparison still uses the original MuJoCo plane.

## Inspect the recording

On a desktop, run the following command from the repository root to open the [README preview](../../README.md#output-preview).

```bash
uv run --frozen python examples/panda/view.py
```

Add `--vertical` to stack the views in a narrow window. The [viewer script](view.py) opens `artifacts/panda/rrd/seed_0.rrd` at half speed, frames the visual meshes and plots the recorded joint error. The blue baseline ends when the arm settles. The white candidate runs until the 2 s timeout. Use the time bar to inspect the gap. This layout hides collision shapes and the floor. The recording stays intact. For the standard telemetry panels, run `uv run --frozen rerun artifacts/panda/rrd/seed_0.rrd` instead.

## Make it pass

Change only `candidate.params.command_deg` from `20` to `70` in [mujoco-ci.yaml](mujoco-ci.yaml). Keep the target and thresholds fixed. Write the passing comparison to a fresh directory.

```bash
uv run --frozen mujoco-ci run -c examples/panda/mujoco-ci.yaml --output-dir artifacts/panda-pass
```

Expect `PASSED (exit=0)` and no new recording. Each seed starts within 2° of the home position. A trial passes once joint 1 stays within 1° of 70° at a speed of at most 5°/s for 25 consecutive steps (50 ms). This checks one simulated joint. Grasping and physical hardware are outside the test.
