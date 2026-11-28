#!/bin/bash
# run.sh OUT_DIR CASE CONFIG...: grade each baseline CONFIG on CASE in the Neuron image, one
# container per config (no network, the chip lock held), appending to OUT_DIR/<case>.jsonl.
set -uo pipefail
# A config gets CONFIG_TIMEOUT seconds (default 90 min) for compile, 3 trials and timing.
OUT=${1:?out dir}; CASE=${2:?case}; shift 2
HARNESS=${HARNESS:-$HOME/megabench-harness}   # branch dnc-trainium-campaign
IMAGE=${IMAGE:-localhost/megabench-agent-neuron:78689e7e2640}
TOOLS=$(cd "$(dirname "$0")" && pwd)
case "$CASE" in *-trn2-tp4) CORES=0-3 ;; *) CORES=0 ;; esac
mkdir -p "$OUT/logs"
for config in "$@"; do
    log=$OUT/logs/$CASE.$config.log
    echo "$(date -Is) start $CASE $config (cores $CORES)"
    flock /tmp/megabench-accelerator.lock \
        timeout --signal=TERM --kill-after=60 "${CONFIG_TIMEOUT:-5400}" \
        ${DOCKER:-docker} run --rm --name "mb-baseline-$$" --network none --shm-size 80g --device /dev/neuron0 \
            -e NEURON_RT_VISIBLE_CORES="$CORES" -e HOME=/tmp -e PYTHONPATH="$HARNESS" \
            -v "$HARNESS:$HARNESS:ro" -v "$TOOLS:/tools:ro" -w /tmp "$IMAGE" \
            python /tools/evaluate.py "$CASE" "$config" > "$log.json" 2> "$log"
    rc=$?
    # timeout stops the docker client, not the container: remove it.
    ${DOCKER:-docker} rm -f "mb-baseline-$$" >/dev/null 2>&1
    if [ -s "$log.json" ]; then tail -n 1 "$log.json" >> "$OUT/$CASE.jsonl"
    else jq -cn --arg c "$CASE" --arg k "$config" --argjson rc "$rc" --arg e "$(tail -c 2000 "$log")" \
            '{case: {id: $c}, baseline_config: $k, status: "crashed", exit: $rc, reason: $e}' >> "$OUT/$CASE.jsonl"
    fi
    echo "$(date -Is) end $CASE $config rc=$rc: $(tail -n 1 "$OUT/$CASE.jsonl" | jq -c '{status, p50: .candidate_timing.cuda_event_p50_ms, wall_seconds}')"
done
