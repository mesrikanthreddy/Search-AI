#!/usr/bin/env bash
# Runs LoRA training and resumes from the latest checkpoint if the process dies.
# Needed on this Mac: macOS intermittently kills long MLX runs with
# "kIOGPUCommandBufferCallbackErrorImpactingInteractivity".
# Note: a resume restores adapter weights, not Adam state. lr_schedule in the config warms up
# the LR on every attempt so the fresh optimizer cannot knock the adapter off course.
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=eval/lora_config.yaml
PY=eval/.venv/bin/python
OUT=$(awk '/^adapter_path:/{print $2}' $CFG)
TOTAL=$(awk '/^iters:/{print $2}' $CFG)
SAVE=$(awk '/^save_every:/{print $2}' $CFG)
MAX_RESTARTS=${MAX_RESTARTS:-60}

done_iters=0
for attempt in $(seq 0 "$MAX_RESTARTS"); do
  latest=$(ls "$OUT"/[0-9]*_adapters.safetensors 2>/dev/null | sort | tail -1)
  extra=()
  if [[ -n "$latest" ]]; then
    done_iters=$((10#$(basename "$latest" | cut -d_ -f1)))
    extra=(--resume-adapter-file "$latest" --val-batches 2)  # skip the long initial val on resumes
  fi
  remaining=$((TOTAL - done_iters))
  if (( remaining <= 0 )); then echo "TRAINING COMPLETE ($done_iters iters)"; exit 0; fi
  echo "=== attempt $attempt: starting at iter $done_iters, $remaining to go ==="
  # Checkpoint names restart from 1 on resume, so save into a temp dir and renumber.
  tmp="$OUT/.run$attempt"; mkdir -p "$tmp"; cp "$OUT/adapter_config.json" "$tmp/" 2>/dev/null || true
  # A resume restarts mlx-lm's data iterator, so vary the shuffle seed per resume;
  # otherwise every attempt re-trains on the same first examples.
  seed=$((42 + done_iters))
  $PY -m mlx_lm lora --config $CFG --iters "$remaining" --adapter-path "$tmp" --seed "$seed" "${extra[@]}"
  status=$?
  for f in "$tmp"/[0-9]*_adapters.safetensors; do
    [[ -e "$f" ]] || continue
    n=$((10#$(basename "$f" | cut -d_ -f1) + done_iters))
    mv "$f" "$OUT/$(printf '%07d' "$n")_adapters.safetensors"
  done
  # keep only the newest checkpoint (each is ~40 MB)
  ls "$OUT"/[0-9]*_adapters.safetensors 2>/dev/null | sort | sed '$d' | xargs rm -f
  cp "$tmp/adapter_config.json" "$OUT/" 2>/dev/null || true
  if (( status == 0 )); then
    mv "$tmp/adapters.safetensors" "$OUT/adapters.safetensors"
    rm -rf "$tmp"; echo "TRAINING COMPLETE ($TOTAL iters)"; exit 0
  fi
  rm -rf "$tmp"
  echo "=== attempt $attempt crashed (exit $status); resuming from last checkpoint ==="
  sleep 5
done
echo "TRAINING FAILED after $MAX_RESTARTS restarts"; exit 1
