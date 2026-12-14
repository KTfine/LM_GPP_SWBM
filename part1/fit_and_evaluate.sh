#!/usr/bin/env bash
# After furnishing this new directory with the abc-cross-v1-diag8 sources and frozen data,
# run bash fit_and_evaluate.sh from any working directory. Reinvoke to resume the same run.
set -eo pipefail
if [[ $# -ne 0 ]]; then echo "Usage: bash fit_and_evaluate.sh" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
exec 8>coordinator.lock
flock -n 8 || { echo "This run is already active"; exit 1; }
python -c 'import json; from pathlib import Path; m=json.loads(Path("data/manifest.json").read_bytes()); assert (m["mode"],m["protocol"])==("frozen","abc-cross-v1-diag8")'
for model in small base bart; do
    if [[ ! -s "weights/$model/source.json" ]]; then python fetch_models.py "$model"; fi
done
python preflight.py sources
python score_experiment.py dev
group() {
    local phase=$1 folder=$2 epochs=$3 failed=0
    local pids=() model pid
    for model in small base bart; do
        if [[ ! -s "$folder/$model/runtime.json" ]]; then
            bash "$here/launch.sh" "$phase" "$model" "$epochs" &
            pids+=("$!")
        fi
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
group pilot pilots 1
python preflight.py budget
# Pilots are separate runs. Each formal model starts at its pretrained weights.
group train runs 30
python select_model.py
group infer predictions 1
python score_experiment.py final
python fixed30_gate.py --check-weights
