#!/usr/bin/env bash
# Run from the remote project root, usually inside a dedicated tmux session.
set -eu
mode=${1:?pilot train or infer}
key=${2:?small base or bart}
epochs=${3:-1}
case "$mode" in pilot|train|infer) ;; *) exit 2 ;; esac
case "$key" in small|base|bart) ;; *) exit 2 ;; esac
case "$epochs" in ''|*[!0-9]*) exit 2 ;; esac
run_dir=$(cd "$(dirname "$0")" && pwd)
project_root=${P6_PROJECT_ROOT:-$(dirname "$run_dir")}
cd "$project_root"
out="$run_dir/logs"
mkdir -p "$out"
exec 9>"$out/${mode}_${key}.lock"
flock -n 9 || { echo "Run already active"; exit 1; }
while true; do
    log="$out/${mode}_${key}_$(date -u +%Y%m%dT%H%M%S).log"
    started=$(date +%s)
    if scripts/run-gpu python -u "$run_dir/model_run.py" "$mode" "$key" --epochs "$epochs" >"$log" 2>&1; then
        echo "EXIT 0 elapsed_seconds=$(( $(date +%s) - started ))" >>"$log"
        break
    else
        rc=$?
        echo "EXIT $rc elapsed_seconds=$(( $(date +%s) - started ))" >>"$log"
        if grep -Fqx "No idle GPU available. P6 command did not start." "$log"; then
            sleep 45
        else
            exit "$rc"
        fi
    fi
done
