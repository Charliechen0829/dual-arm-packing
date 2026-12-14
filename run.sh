#!/bin/bash
# First launch installs the locked Linux environment and verifies the public base weights.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-one}
case "$mode" in
  one|ten|setup|compare) if [ "$#" -gt 0 ]; then shift; fi ;;
  --seed|--fault) mode=one ;;
  *) echo "Usage: bash run.sh [setup|one [--seed N --fault none|gripper|vision]|ten|compare]" >&2; exit 2 ;;
esac
if [ "$mode" != one ] && [ "$#" -gt 0 ]; then echo "Unexpected parameters" >&2; exit 2; fi
export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=180
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
if [ "${CUDA_VISIBLE_DEVICES-undefined}" = "" ]; then
    echo "CUDA_VISIBLE_DEVICES is empty. Select an available CUDA device before starting." >&2
    exit 1
fi
if [[ -n "${TA_PYTHON:-}" ]]; then
    py=$TA_PYTHON
else
    py=.venv/bin/python
    if [ ! -x "$py" ]; then
        "${PYTHON:-python3.12}" -m venv .venv
    fi
    "$py" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use CPython 3.12"'
    lock=$(sha256sum requirements.lock pytorch.lock | sha256sum)
    if [ ! -f .venv/verified-lock ] || [ "$(cat .venv/verified-lock)" != "$lock" ]; then
        echo 'Installing locked wheels for Linux x86-64 and CUDA 13'
        pipargs=(--no-deps --no-compile --only-binary=:all: --require-hashes --retries 5)
        if [ -n "${WHEELHOUSE:-}" ]; then
            "$py" -m pip install "${pipargs[@]}" --no-index --find-links "$WHEELHOUSE" -r pytorch.lock -r requirements.lock
        else
            "$py" -m pip install "${pipargs[@]}" --index-url https://download.pytorch.org/whl/cu130 -r pytorch.lock
            "$py" -m pip install "${pipargs[@]}" --index-url https://pypi.org/simple -r requirements.lock
        fi
        printf '%s\n' "$lock" > .venv/verified-lock
    fi
fi
"$py" - <<'PY'
import sys
import torch, peft, mujoco, robosuite
from transformers import Qwen3_5ForConditionalGeneration
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the NVIDIA driver and device visibility.")
print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "MuJoCo", mujoco.__version__, torch.cuda.get_device_name(0), flush=True)
PY
"$py" prepare_weights.py
if [ "$mode" = setup ]; then echo 'Ready. Run bash run.sh or bash run.sh ten.'; exit 0; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
model=${NESO_DIR:-models/Neso-4B}
out="runs/$mode-$(date +%Y%m%d-%H%M%S)-$$"
echo "Running a fresh simulation in $out"
base=(--method sft --model "$model" --adapter models/packing-lora --video)
if [ "$mode" = compare ]; then
    "$py" evaluate.py "$out" --methods baseline --video --plots
    "$py" batch_eval.py "$out" --method neso --model "$model" --batch 10 --video
    "$py" batch_eval.py "$out" "${base[@]}" --batch 10
    "$py" report_results.py "$out" --video
    "$py" runtime/summarize_behavior.py "$out"
    echo "See $out/summary.csv"
    exit 0
elif [ "$mode" = ten ]; then
    "$py" batch_eval.py "$out" "${base[@]}" --batch 10
else
    "$py" episode.py "${base[@]}" --seed 5058100 --fault none --out "$out" "$@"
fi
"$py" verify_run.py "$mode" "$out"
