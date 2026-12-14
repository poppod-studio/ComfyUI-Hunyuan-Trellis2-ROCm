#!/bin/bash
# Run both example workflows end to end (fast first with an empty cache, then quality reusing the Hunyuan stage).
# usage: COMFY=host:8188 bench/run_presets.sh [patch.json]   (python with websocket-client in $PY)
cd "$(dirname "$0")/.."
PY=${PY:-python3}
PATCH=${1:-bench/patches/input_house.json}
$PY bench/run_bench.py example_workflows/api/hunyuan21_trellis2_texture_fast.json preset_fast "$PATCH" | tee bench/results/preset_fast.log
KEEP_CACHE=1 $PY bench/run_bench.py example_workflows/api/hunyuan21_trellis2_texture_quality.json preset_quality "$PATCH" | tee bench/results/preset_quality.log
