# mujoco-ci

**Catch physics regressions before you merge.** Compare MuJoCo models or Python controllers on CPU. Get a Markdown report, JSON results and optional 3D replays for failed runs.

[Panda demo](examples/panda/README.md) · [Quickstart](#quickstart) · [GitHub Actions](#review-pull-requests)

## Output preview

The [Franka Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) must settle at **70°** on joint 1. A **20°** command leaves the arm **50° short**. Both versions run without diverging, yet task success drops from **5/5 to 0/5**.

<picture>
  <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/panda-sweep-vertical.png">
  <source media="(max-width: 600px)" srcset="docs/assets/panda-sweep-vertical.gif">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/panda-sweep.png">
  <img src="docs/assets/panda-sweep.gif" alt="Panda joint 1 in Rerun. The blue baseline reaches 70°. The white candidate stops at 20°, leaving 50° of error." width="960">
</picture>

*Seed 0 in the [Panda replay view](examples/panda/view.py) at half speed. The blue baseline settles in 1.35 s. The white candidate times out at 2 s.* [Still frame](docs/assets/panda-sweep.png)

**From `report.md`** · ❌ **FAILED** (`panda-sweep`)

| Metric | Baseline | Candidate | Delta | Gate Rule | Status |
| :--- | ---: | ---: | ---: | :--- | :---: |
| Success Rate | 100.0% | 0.0% | -100.0% | `>= 100.0%` | ❌ |
| joint_error_deg | 0.28 | 50.00 | +49.72 | `<= 1.00` | ❌ |

<details>
<summary>See the CLI output and JSON result</summary>

The command reports the failed comparison and exits with code 1.

```text
[mujoco-ci] panda-sweep: FAILED (exit=1)
```

Selected fields from `summary.json` show which trials passed before the change and now fail.

```json
{
  "name": "panda-sweep",
  "passed": false,
  "exit_code": 1,
  "regressed_seeds": [0, 1, 2, 3, 4]
}
```

The [example configuration](examples/panda/mujoco-ci.yaml) saves one replay, `rrd/seed_0.rrd`. The table reports the largest final joint error across all five seeds.

</details>

## Quickstart

**0.2.0a2 · Alpha** — start with advisory checks. The runner needs no GPU, OpenGL renderer, PyTorch or JAX.

The small [contact demo](examples/contact-drift/demo.py) uses a bundled scene and needs no robot download. Run these commands from a checkout or an unpacked source archive with Git, [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --frozen --dev
uv run --frozen python examples/contact-drift/demo.py --output artifacts/contact-demo
```

Expect **PASSED (0)** for the unchanged scene, then **FAILED (1)** for the modified scene. The demo verifies both outcomes and five recordings, then exits 0. It creates and removes a separate temporary Git project. Use a fresh output directory for each run, or omit `--output` for a new directory.

- Open `artifacts/contact-demo/changed/report.md` for the review and `summary.json` beside it for full precision.
- On a machine with a display, open a replay with `uv run --frozen rerun artifacts/contact-demo/changed/rrd/seed_3.rrd`.
- To check only the local controller integration, run `uv run --frozen mujoco-ci run --config examples/mujoco-ci.yaml --output-dir artifacts/smoke`. This deliberately compares identical controllers.

<details>
<summary>Why the contact demo fails even though all five runs finish</summary>

In this example a 1 kg sphere drops onto a plane. One edit changes the contact response in [drop.xml](examples/contact-drift/drop.xml).

```diff
-    <geom solref="0.02 1"/>
+    <geom solref="0.04 1"/>
```

Both versions finish all five runs. The candidate stays below the absolute depth limit but exceeds the allowed change.

| Check | Base | Candidate | Limit | Result |
|---|---:|---:|---|---|
| Maximum penetration | 8.69 mm | 17.37 mm | 20 mm | Pass |
| Increase in batch maximum | — | +8.68 mm | 3 mm | **Fail** |

The deepest contact occurred at 156 ms on seed 3, between `floor` and `tip`. Seed 4 had the largest paired increase. The recorder prioritizes both. These are measurements from the example on Apple Silicon with MuJoCo 4.1.0. [Soft contacts](https://mujoco.readthedocs.io/en/4.1.0/modeling.html#solver-parameters) naturally allow penetration. Calibrate limits on your own accepted changes.

</details>

## Add a check to your project

From a separate Git repository, point `TOOL` to the checkout of this project. Use a dedicated environment. The core package installs MuJoCo, NumPy and PyYAML. Append `[rerun]` to the installation path for recordings.

```bash
TOOL=/absolute/path/to/mujoco-ci
uv venv --python 3.12 .venv-mjci
uv pip install --python .venv-mjci/bin/python "$TOOL"
.venv-mjci/bin/mujoco-ci init --scene path/to/robot.xml
.venv-mjci/bin/mujoco-ci run --baseline-ref HEAD --output-dir artifacts/local
```

Replace the example scene path with an existing, tracked XML file. Compare your uncommitted edit against HEAD, or use a base commit SHA for a committed branch. The XML and referenced assets must be available in both revisions. The generated YAML lives in your project root. Keep virtual environments and artifacts out of Git.

`init --profile` supports `model-stability`, `locomotion`, `manipulation` and `custom`. Use `--attitude-body torso` for an upright body. Robot arms can opt out of tilt checks. The templates set example thresholds, never universal limits.

## Review pull requests

Use the [external workflow template](examples/pull-request.yml.example) in the repository that owns your model. Set the action owner and full SHA to a publicly accessible revision before enabling the workflow. A full checkout makes the base commit available. The action compares the PR merge result with the PR base by default. An explicit Git ref or snapshot takes precedence.

- Regression produces a warning by default. Set `fail-on-regression: "true"` to fail the job. Configuration or runtime errors always fail the action.
- Set `record: "false"` to skip the replay dependencies. The local CLI also supports `--no-record`.
- The example for external projects uses the job summary and downloadable artifacts. The [same-repository example](.github/workflows/mujoco-ci-example.yml) also updates a comment for eligible same-repository PRs.
- CLI exit codes are **0** for no enforced violation, **1** for regression or divergence and **2** for invalid input or runtime failure. With no active rules, the CLI labels the result **MONITOR ONLY** and the action sets `monitor-only=true` and `passed=false`.

## What the result means

| Mode | Use it for | Replay on failure |
|---|---|---|
| `git_worktree` | The same model or policy path changed across revisions | Both versions |
| `dual_entrypoint` | Two controllers against one scene | Both versions |
| `baseline_json` | Comparing to a compatible saved candidate | Candidate only |

A relative limit detects an increase over the reference. Combine it with an absolute limit when an existing offset or collision is unacceptable. For a new or renamed controller configuration, provide `baseline.controller` or `baseline.params` explicitly.

A stable zero-input rollout alone cannot prove that a task succeeded. Score policies against the same goal with [an independent evaluator](docs/ARCHITECTURE.md#evaluators-and-custom-costs). Torque and force are reported separately. Absolute mechanical work is a proxy for effort, not a battery measurement. Results depend on the model and test conditions and do not establish physical robot performance.

[Configuration, exact metrics and migration](docs/ARCHITECTURE.md) · [ONNX example](examples/onnx_controller.py) · [Apache-2.0](LICENSE)
