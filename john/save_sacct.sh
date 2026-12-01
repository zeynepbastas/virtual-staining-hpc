#!/bin/bash
# Save Slurm's own record of one or more finished jobs next to the CSV rows, so queue wait
# and task start times are traceable like every other number in the paper.
#
#     bash john/save_sacct.sh <array job id>            # the vs-array job
#     bash john/save_sacct.sh <pool job id>             # the vs-cpu (workers sweep) job
#     MEMBER=john bash john/save_sacct.sh 64001 64002   # several at once
#
# Writes results/raw/<member>/sacct_<job id>.txt (pipe separated, one line per job or array
# task). The .txt extension keeps it out of vspipe.analyze, which reads only *.csv.

set -euo pipefail
if (( $# == 0 )); then
    echo "usage: bash john/save_sacct.sh <job id> [<job id> ...]" >&2
    exit 1
fi

MEMBER=${MEMBER:-$USER}
OUT_DIR="results/raw/${MEMBER}"
mkdir -p "$OUT_DIR"

for JOB in "$@"; do
    OUT="${OUT_DIR}/sacct_${JOB}.txt"
    # -X: one line per allocation (no .batch / .extern steps). -P: pipe separated with a header.
    sacct -X -P -j "$JOB" \
        --format=JobID,JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocCPUS \
        > "$OUT"
    echo "wrote $OUT"
    column -t -s '|' "$OUT" || cat "$OUT"
done
