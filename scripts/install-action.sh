#!/usr/bin/env bash
set -euo pipefail
export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/mujoco-ci-venv"
OPTIONS=(--no-dev --no-editable --frozen --project "$GITHUB_ACTION_PATH" --python "$PY_VERSION")
if [[ "$RECORD" == true ]]; then
  OPTIONS+=(--extra rerun)
fi
uv sync "${OPTIONS[@]}"
if [[ -n "$EXTRA_DEPS" ]]; then
  read -r -a packages <<< "$EXTRA_DEPS"
  uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" "${packages[@]}"
fi
