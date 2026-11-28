#!/bin/bash
# CPU benchmark on one Markov node: loops over worker counts (John) or any other sweep.
#
# Submit from the repo root:   sbatch slurm/cpu.sbatch
# Check partition names first: sinfo -o "%P %G %D"   (edit --partition below if needed)
#
# Every run of vspipe.run inside this job appends to results/raw/<member>/<jobid>.csv,
# so one job produces one CSV file whose name is the job id. Keep the slurm-<jobid>.out
# file as well: that is what makes every number in the paper traceable.

#SBATCH --job-name=vs-cpu
#SBATCH --account=csds438
#SBATCH --partition=markov_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ---- environment: pick ONE of the two lines below --------------------------------------
# a) python modules on the cluster (adjust the module name to what `module avail` shows)
# module load Python/3.11 && source .venv/bin/activate
# b) the project container (build it once with: singularity build container/vspipe.sif container/vspipe.def)
#    Markov has Singularity as a module (no apptainer command). Bind the parent folder so
#    the container sees both the repo and ../vs_dataset.
set +u; module load singularity/4.3.1; set -u   # Lmod can trip over set -u
PYTHON="singularity exec --bind $(dirname "$SLURM_SUBMIT_DIR") container/vspipe.sif python"
# -----------------------------------------------------------------------------------------

MEMBER=${MEMBER:-$USER}
DATA=${DATA:-../vs_dataset}
FIELDS=${FIELDS:-"test0 test1 test2 train0 train1 train2"}
TRIALS=${TRIALS:-5}

echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus"
$PYTHON -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"

# Strong scaling: number of worker processes, one thread each (John's experiment).
for WORKERS in 1 2 4 8 16 24; do
    $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS \
        --device cpu --workers "$WORKERS" --threads 1 --batch 32 \
        --tile 256 --overlap 16 --weights random --trials "$TRIALS" \
        --experiment cpu_workers --member "$MEMBER"
done

# Inside one process: threads x batch size (Zeynep's experiment). Uncomment to run.
# for THREADS in 1 2 4 8 24; do
#     for BATCH in 1 8 32 128; do
#         $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS \
#             --device cpu --workers 1 --threads "$THREADS" --batch "$BATCH" \
#             --tile 256 --overlap 16 --weights random --trials "$TRIALS" \
#             --experiment cpu_threads_batch --member "$MEMBER"
#     done
# done

# Tile size and overlap (Rachel's experiment). Uncomment to run.
# for TILE in 128 256 512; do
#     $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS \
#         --device cpu --workers 8 --threads 1 --batch 32 \
#         --tile "$TILE" --overlap 16 --weights random --trials "$TRIALS" \
#         --experiment tile_size --member "$MEMBER"
# done
