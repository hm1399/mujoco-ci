#!/usr/bin/env bash
set -euo pipefail
BIN="$RUNNER_TEMP/mujoco-ci-venv/bin"
cmd=("$BIN/mujoco-ci" run --config "$CONFIG" --output-dir "$OUT_DIR")
if [[ -n "$SNAPSHOT" ]]; then cmd+=(--baseline-json "$SNAPSHOT"); fi
if [[ -n "$BASE_REF" ]]; then
  cmd+=(--baseline-ref "$BASE_REF")
elif [[ "$COMPARE_PR" == true && -n "$PR_BASE" && -z "$SNAPSHOT" && -z "$SAVE_SNAPSHOT" ]]; then
  cmd+=(--pr-base "$PR_BASE")
fi
if [[ -n "$SAVE_SNAPSHOT" ]]; then cmd+=(--save-baseline "$SAVE_SNAPSHOT"); fi
if [[ "$RECORD" == false ]]; then cmd+=(--no-record); fi
rc=0
"${cmd[@]}" || rc=$?

# An old summary must never turn a configuration error into a pass.
if [[ "$rc" != 0 && "$rc" != 1 ]] || [[ ! -f "$OUT_DIR/summary.json" || ! -f "$OUT_DIR/report.md" ]]; then
  printf 'exit_code=2\npassed=false\n' >> "$GITHUB_OUTPUT"
  echo "::error::MuJoCo comparison did not complete."
  exit 2
fi
"$BIN/python" - "$OUT_DIR" "$rc" >> "$GITHUB_OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
data = json.loads((out / "summary.json").read_text())
if data["exit_code"] != int(sys.argv[2]):
    raise SystemExit("Inconsistent MuJoCo exit code.")
print("passed=" + str(data["passed"] and not data["monitor_only"]).lower())
print("monitor_only=" + str(data["monitor_only"]).lower())
print("failed_seeds=" + ",".join(map(str, data["failed_seeds"])))
print("exit_code=" + sys.argv[2])
for key, name in (("report_markdown","report.md"), ("report_json","summary.json"), ("rrd_dir","rrd")):
    print(f"{key}={out / name}")
PY
cat "$OUT_DIR/report.md" >> "$GITHUB_STEP_SUMMARY"
if [[ "$rc" == 1 ]]; then
  if [[ "$BLOCK" == true ]]; then exit 1; fi
  echo "::warning::Regression detected. See the MuJoCo job summary."
fi
