#!/bin/bash
# Slurm job array variant of the strong scaling experiment (John).
#
# The process pool run (slurm/cpu.sbatch, SWEEP=workers) is ONE job with 24 cores that goes
# through the six fields one after another and spreads each field's tiles over 24 workers.
# This array splits the same work the other way: SIX independent tasks, one field each,
# 4 cores and 4 workers per task, so 6 x 4 = 24 cores in total, the same as the 24-worker pool.
#
#   task id   0      1      2      3       4       5
#   field     test0  test1  test2  train0  train1  train2
#
# Submit from the repo root:
#     MEMBER=john sbatch slurm/array.sbatch
# After it finishes, save the scheduler record (submit, start and end time of every task):
#     bash john/save_sacct.sh <array job id>
#
# Every task writes its rows to results/raw/<member>/<task job id>.csv (each array task has
# its own SLURM_JOB_ID). The task's log goes to slurm-<array id>_<task id>.out.
# Settings match the pool sweep: --threads 1 --batch 32 --tile 256 --overlap 16, random
# weights, 5 trials, one untimed warm-up pass.

#SBATCH --job-name=vs-array
#SBATCH --account=csds438
#SBATCH --partition=markov_cpu
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Same environment as slurm/cpu.sbatch: the project container through the Singularity module,
# with the parent folder bound so the container sees both the repo and ../vs_dataset.
set +u; module load singularity/4.3.1; set -u   # Lmod can trip over set -u
PYTHON="singularity exec --bind $(dirname "$SLURM_SUBMIT_DIR") container/vspipe.sif python"

MEMBER=${MEMBER:-$USER}
DATA=${DATA:-../vs_dataset}
TRIALS=${TRIALS:-5}
WORKERS=${WORKERS:-$SLURM_CPUS_PER_TASK}   # one worker per core, 1 thread each
read -r -a FIELD_LIST <<< "${FIELDS:-test0 test1 test2 train0 train1 train2}"

TASK=${SLURM_ARRAY_TASK_ID:?this script must be submitted as a job array}
if (( TASK >= ${#FIELD_LIST[@]} )); then
    echo "task $TASK has no field (only ${#FIELD_LIST[@]} fields: ${FIELD_LIST[*]})" >&2
    exit 1
fi
FIELD=${FIELD_LIST[$TASK]}

echo "array job ${SLURM_ARRAY_JOB_ID} task ${TASK} (job ${SLURM_JOB_ID}) on ${SLURMD_NODENAME:-unknown}, " \
     "${SLURM_CPUS_PER_TASK} cpus, field ${FIELD}, ${WORKERS} workers, member ${MEMBER}"
echo "task start $(date -Iseconds)"

# WORKERS=1 would skip the pool entirely, which is a valid but different configuration.
$PYTHON -m vspipe.run --data "$DATA" --fields "$FIELD" \
    --device cpu --workers "$WORKERS" --threads 1 --batch 32 \
    --tile 256 --overlap 16 --weights random --trials "$TRIALS" \
    --experiment cpu_array --member "$MEMBER"

echo "task end $(date -Iseconds)"
