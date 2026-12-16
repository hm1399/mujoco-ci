# Configuration and comparison contract

Applies to 0.2.0a2. The YAML schema is version 1. Reusable results carry a separate metric version because the definitions of effort, contact sampling and termination changed.

## Start with one model

```yaml
schema_version: 1
name: foot-contact
mode: git_worktree
scene:
  mjcf: drop.xml
  monitor_attitude: false
simulation:
  seeds: [0, 1, 2, 3, 4]
  max_steps: 300
  control_decimation: 1
  reset_noise_qpos: 0.003
  reset_noise_qvel: 0.005
  attitude_max_tilt_deg: 30
task:
  evaluator: stability
candidate:
  controller: null
gate:
  max_penetration_m:
    max_abs: 0.020
    max_delta: 0.003
recording:
  enabled: true
  fps: 25
  max_failed_rrds: 5
  prefer_mjcf_tree: false
  output_dir: artifacts/rrd
report:
  markdown_path: artifacts/report.md
  json_path: artifacts/summary.json
```

Run `mujoco-ci run --config mujoco-ci.yaml --baseline-ref HEAD` in a Git repository where the scene is already tracked. The candidate is the working copy. The base revision must resolve locally. Use a full checkout for comparisons with older revisions.

- Scene paths, file-based entrypoints, YAML snapshot paths and YAML output paths are relative to the configuration. CLI output and snapshot paths are relative to the invocation directory. `--output-dir` overrides the report and recording directories together. Use a fresh directory for each comparison. The CLI leaves previously written files intact.
- A model runs in memory with no renderer. A new data object and a seeded NumPy generator are created for each episode. The generator perturbs scalar joints within their limits, free-joint translations, and velocities. Match joint topology and ordering if you require matched initial perturbations. Seed any policy randomness in its reset hook.
- Tilt monitoring defaults to the first non-world body. For upright robots set `scene.attitude_body` explicitly. For tasks where tilt is intentional, set `monitor_attitude: false` and remove the tilt gate. Known soft contacts may be excluded with `scene.ignore_geom_pairs: [[sole, mat]]`.
- `controller: null` applies zero input. Controllers are classes or factories accepting keyword `params`, instances with `step(model, data, step_idx)`, or simple functions with that signature. Return a vector of length `model.nu` or return `None` to leave controls unchanged. Optional `reset(model, data, seed)` starts each episode. A controller instance is reused across seeds, so reset all state. Callbacks use zero-based step indices. Reported steps count completed intervals.
- `mujoco-ci init --scene robot.xml` writes a new config without replacing an existing file. The model-stability and manipulation profiles start with a relative penetration limit and no tilt monitoring. Locomotion additionally checks the change in unstable episodes. Custom starts with an empty gate. Set `--attitude-body`, `--controller` and `--evaluator` as appropriate.

## Evaluators and custom costs

Use a task definition shared by both policies. A controller may stop a rollout early. Only a successful evaluation at termination earns credit. Policies and hooks are trusted project code. Evaluators and metric functions should treat the model and state as read-only.

| Evaluator | Completion rule |
|---|---|
| `stability` | Full horizon, no divergence and no monitored instability. A stability pass is not task completion. |
| `builtin:balance_bot` | Read the scene's target marker. Require 20 consecutive physics steps near the marker with low velocity and an upright pole. |
| `file.py:Class` or `module:Class` | Instantiate per seed with `task.params`. Optional reset, then `is_success(model, data, step_idx)` after each physics step. A true result ends the task. |
| `file.py:predicate` | Plain boolean function with the same signature and no params. |
| `auto` (default) | The benchmark uses the independent balance task. Other controllers with an `is_success` hook report their own terminal score, labeled in the report. Without a hook, apply the stability rule. Prefer explicit evaluators for task comparisons. |

Example with the built-in model, saved as a YAML file alongside `scoring.py`:

```yaml
scene: {mjcf: "builtin:balance_bot", attitude_body: pole}
simulation: {seeds: [0, 1, 2], max_steps: 300}
baseline: {controller: "mujoco_ci.benchmarks.controllers:HealthyController"}
candidate:
  controller: mujoco_ci.benchmarks.controllers:HealthyController
  params: {target_x: 0.40}
task: {evaluator: "builtin:balance_bot", params: {settle_steps: 20}}
metrics:
  goal_error_m: {function: "scoring.py:error", reduce: final}
gate:
  success_rate: {min_abs: 0.8, max_drop: 0.05}
  goal_error_m: {max_abs: 0.05}
```

```python
def error(model, data, step_idx):
    goal = float(model.geom("target_marker").pos[0])
    return abs(float(data.joint("cart_x").qpos[0]) - goal)
```

A custom metric returns a finite non-negative cost after each step. Choose `peak` (default) or `final` within an episode. The gate takes the maximum across seeds. Terminal costs are useful for target error. Peak costs are useful for speed limits. Metric names use lowercase ASCII identifiers and cannot shadow built-ins. Version scorer code with the project.

## Measurements and limits

| YAML key | Episode value | Across seeds |
|---|---|---|
| `success_rate` | Task success or stable completion as specified above | Fraction |
| `task_duration_s` | Time to successful termination, full horizon for failures | Mean |
| `max_penetration_m` | Deepest non-excluded active contact with negative distance after filtering ignored geometry pairs | Maximum |
| `peak_joint_force_n` | Largest absolute post-transmission force on slide or free translation DOFs | Maximum |
| `peak_joint_torque_nm` | Largest absolute post-transmission torque on hinge, ball or free rotation DOFs | Maximum |
| `control_energy_j` | Integral of absolute mechanical power over the executed trajectory | Mean |
| `attitude_instability_rate` | Monitored body local Z tilts past the limit relative to world Z, or the episode diverges | Fraction |

The runner samples the initial state and refreshes position, velocity and actuation stages after integration. It checks for invalid state both before and after stepping and watches MuJoCo's bad-position, velocity, acceleration and control warnings, including automatic resets. Candidate divergence always fails. A diverged reference is invalid. See [MuJoCo state consistency](https://mujoco.readthedocs.io/en/4.1.0/computation/index.html#consistency-in-mjdata).

Mechanical work uses the trapezoidal average of the start and end values of `sum(abs(qfrc_actuator * qvel))` under the held command, multiplied by the time step. It measures absolute generalized mechanical work. It cannot measure battery losses or energy recovery. Force and torque record the responsible joint. Contact reports use millimeters, while YAML limits and JSON retain meters.

For success, specify a minimum `min_abs` or a maximum decrease `max_drop`. For other metrics, use `max_abs`, `max_delta` or `max_ratio`. Rates are fractions. All active tests must pass. When the base is zero, absolute or delta limits take precedence. With only a ratio, increases above 1e-9 fail. Relative limits require a base. Batch limits compare aggregates, while per-seed changes guide recording. With five seeds the success rate changes in 20 percentage point increments.

## Baselines and provenance

| Selection | Behavior |
|---|---|
| `dual_entrypoint` (CLI default) | Load separate models from the same scene for two local controller entrypoints. |
| `--baseline-ref REF` or `mode: git_worktree` with `baseline.git_ref` | Run the base revision in a detached temporary worktree and separate worker. Use the current engine for both versions. |
| `--baseline-json FILE` or `mode: baseline_json` with `baseline.snapshot_path` | Run only the candidate against saved results. Only the candidate trajectory is available. |

To initialize a snapshot, set `mode: baseline_json` with no snapshot path, then run `mujoco-ci run --save-baseline known-good.json`. A passing dual run can also export its candidate. Compare with `mujoco-ci run --baseline-json known-good.json`. Failed runs never promote the candidate and a command may not overwrite its own input snapshot. Review snapshots before adopting them, especially those created in monitor-only mode.

The worktree worker honors explicit baseline controller and parameters, including explicit null. When neither is set, a tracked YAML file supplies the earlier candidate policy and parameters. For a missing or renamed configuration, a policy comparison requires an explicit baseline controller or parameters. Use `baseline: {params: {}}` to select the earlier controller's default arguments, or supply the accepted settings. Pure zero-input checks still work against an XML-only base commit. Reference local code and assets by project-relative paths. Untracked files, external absolute paths and separately installed packages do not acquire revision isolation. Both runs use the current simulation protocol, rules and evaluator specification. Entrypoint files for custom scoring must match where verified.

The JSON summary includes provenance for both sides, resolved commit IDs when available, the main XML and policy file hashes, parameters and comparison settings. HEAD identifies the parent of uncommitted edits. Hashes cover the named files, not all transitive assets or imports. Keep private values out of controller and task parameters if you share the report.

Snapshot comparison checks the simulation settings and seed list, timestep, monitored body, contact exclusions, evaluation settings, metric version, Python major/minor version, MuJoCo and NumPy versions, OS and architecture. Changing a model or controller is allowed. Changing a comparison condition requires a fresh reference. A seed fixes the runner's initial perturbations. Third-party controllers remain responsible for their own randomness.

## Evidence and automation

- JSON and Markdown are always written for completed checks. The JSON separates unsuccessful episodes, previously successful seeds now failing, and seeds selected for evidence after a failed gate. CLI exit codes are 0 for no violation, 1 for regression or candidate divergence, and 2 for setup or execution errors.
- Recording requires the `rerun` extra, `recording.enabled` and no `--no-record`. The runner buffers decimated traces while recording is enabled. Only a failed gate writes recordings. A missing optional dependency is reported without changing the comparison result.
- Prioritize divergence, failed metric peaks and the largest paired increases before filling remaining slots. Keep first crossings, short peak samples and terminal frames alongside regular samples. The replay includes event logs and separate force and torque series. The baseline uses its own compiled geometry. Unbounded world planes skipped by the native Rerun importer are displayed as finite surfaces at the original pose. This does not change the physics. Recordings are diagnostic, not a complete physical-state checkpoint.
- In the composite Action, use `config`, `output-dir`, `baseline-ref`, `baseline-json`, `save-baseline`, `compare-pr-base`, `record`, `python-version`, `extra-deps` and `fail-on-regression`. Set `compare-pr-base: "false"` for a deliberate same-tree test. The Action installs the locked package. Additional controller dependencies are user supplied.
- Outputs include `passed`, `monitor-only`, `exit-code`, `failed-seeds`, `report-markdown`, `report-json` and `rrd-dir`. Monitor-only runs return CLI exit 0 but do not claim an enforced pass. A warning-only regression emits exit-code 1 and keeps the step successful. A runtime error fails the step and sets exit-code 2. Installation failures may occur before outputs exist.

## Migration from 0.1

1. Rebuild old snapshots. The previous format lacks the comparison contract and used different measurement definitions.
2. Move limits on slide joints from `peak_joint_torque_nm` to `peak_joint_force_n`. If both types are present, choose a limit for each. Recalibrate mechanical work after the integration change.
3. Move benchmark settling tolerances to `task.params`. Set `task.evaluator: builtin:balance_bot`. Benchmark controllers only produce actions. Existing custom hooks must still report success at termination.
4. Install the replay extra for recordings or use the dev dependency group. Use `record: "false"` for a smaller GitHub job.
5. To preserve blocking CI behavior, set `fail-on-regression: "true"`. Explicitly opt out of the automatic PR base comparison for local two-entrypoint tests.
