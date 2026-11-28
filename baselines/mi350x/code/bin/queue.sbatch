#!/bin/bash
# Work through a queue file of run.sh argument lines on one MI350X, one item at a time.
# Lines already listed in QUEUE.done are skipped, so a timed-out job can be resubmitted as is.
#   sbatch -q alloc_piper_09082026_09302027 bin/queue.sbatch queues/NAME.txt
#SBATCH -J kbl
#SBATCH -p mi3501x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o <campaign-dir>/kbl/logs/%x-%j.out
set -uo pipefail
K=<campaign-dir>/kbl
Q=$1; touch "$Q.done"
echo "job $SLURM_JOB_ID on $(hostname): $Q"
while IFS= read -r line; do
    [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
    grep -qxF -- "$line" "$Q.done" && continue
    echo "$(date -Is) start: $line"
    # shellcheck disable=SC2086
    bash "$K/bin/run.sh" $line
    echo "$line" >> "$Q.done"
done < "$Q"
echo "$(date -Is) queue done"
