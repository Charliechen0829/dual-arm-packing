#!/bin/bash
# Standalone Python 3.13 feedback controller, independent of the learned policy.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    if [ -e /dev/nvidia0 ]; then export MUJOCO_GL=egl; else export MUJOCO_GL=osmesa; fi
fi
if [ "$MUJOCO_GL" = osmesa ]; then
    unset CUDA_VISIBLE_DEVICES
    export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=${LP_NUM_THREADS:-8}
fi
py=.venv-controller/bin/python
interpreter=${PYTHON:-python3.13}
if ! command -v "$interpreter" >/dev/null && [ -x "$HOME/.local/bin/python3.13" ]; then
    interpreter="$HOME/.local/bin/python3.13"
fi
if [ ! -x "$py" ]; then "$interpreter" -m venv .venv-controller; fi
"$py" -c 'import sys; assert sys.version_info[:2]==(3,13), "Use CPython 3.13"'
lock=$(sha256sum controller.lock)
if [ ! -f .venv-controller/verified-lock ] || [ "$(cat .venv-controller/verified-lock)" != "$lock" ]; then
    opts=(--index-url https://pypi.org/simple)
    if [ -n "${WHEELHOUSE:-}" ]; then opts=(--no-index --find-links "$WHEELHOUSE"); fi
    "$py" -m pip install "${opts[@]}" --no-compile --no-deps --require-hashes --only-binary=:all: --timeout 180 -r controller.lock
    printf '%s\n' "$lock" > .venv-controller/verified-lock
fi
"$py" runtime/compat41.py
out="runs/controller-$(date +%Y%m%d-%H%M%S)-$$"
if [ "${1:-}" = ten ]; then
    "$py" course_trials.py "$out"
    echo "See $out/summary.json"
else
    if [ "$#" = 0 ]; then set -- --seed 5058102 --fault gripper; fi
    "$py" episode.py --method baseline --seed 5058102 --video --out "$out" "$@"
    "$py" - "$out" <<'PY'
from pathlib import Path
import json,sys
from report_results import audit_trial
from evaluate import plot_run
p=Path(sys.argv[1])
m=json.loads((p/'episode.json').read_text())
audit_trial(p,"baseline",m["seed"],m["fault"],video=True)
plot_run(p)
print("PASS" if m["success"] else "FAIL",f"{m['stage']}/7",p/'episode.mp4')
PY
fi
