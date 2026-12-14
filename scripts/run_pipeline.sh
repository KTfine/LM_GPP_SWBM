#!/usr/bin/env bash
# Run in a clean checkout. Each stage reads its predecessor's verified output.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export P6_PROJECT_ROOT=${P6_PROJECT_ROOT:-$root}

# The shared course launcher changes directory. Pass absolute paths to Python.
gpu() {
    local log="$root/output/launcher-$1.log"
    shift
    while true; do
        if "$P6_PROJECT_ROOT/scripts/run-gpu" python -B -u "$@" 2> "$log"; then
            return
        else
            local rc=$?
            cat "$log" >&2
            grep -Fqx "No idle GPU available. P6 command did not start." "$log" || return "$rc"
            sleep 45
        fi
    done
}

train() {
    if [[ -n "${PPNL_RAW:-}" ]]; then
        python -B part1/rebuild_data.py --raw-from "$PPNL_RAW"
    else
        python -B part1/rebuild_data.py
    fi
    bash part1/fit_and_evaluate.sh
}

feedback() {
    python -B part1/handoff.py
    python -B part2/prepare.py --handoff part1/handoff.json
    gpu feedback-dev "$root/part2/run.py" dev
    gpu feedback-test "$root/part2/run.py" test
    python -B part2/replay.py --archive part1
    python -B part2/handoff.py
}

search() {
    for split in dev test; do
        python -B advanced/prepare.py "$split" --p1 part1/handoff.json --p2 part2/handoff.json
        local prefix="$root/advanced/inputs/$split"
        gpu "search-$split" "$root/advanced/infer.py" "$split" \
            --manifest "$prefix.manifest.json" --inputs "$prefix.jsonl" \
            --probes "$prefix.probes.jsonl" --out "$root/advanced/results"
        python -B advanced/audit.py "$split" --p2 part2/results
        if [[ "$split" == dev ]]; then
            python -B advanced/contract.py lock
        fi
    done
}

ablation() {
    for split in dev test; do
        gpu "ablation-$split" "$root/advanced/greedy_diag8/run.py" "$split"
        python -B advanced/greedy_diag8/audit.py "$split"
    done
}

holdout() {
    python -B supplementary/map_audit.py --part1 part1
    if [[ ! -f supplementary/predictions.jsonl ]]; then
        gpu holdout "$root/supplementary/run_holdout.py"
    fi
    python -B supplementary/score.py
}

mkdir -p output
case "${1:-all}" in
    train|feedback|search|ablation|holdout) "$1" ;;
    all)
        train
        feedback
        search
        ablation
        holdout
        python -B scripts/export_results.py
        ;;
    *) echo "Choose all, train, feedback, search, ablation or holdout." >&2; exit 2 ;;
esac
