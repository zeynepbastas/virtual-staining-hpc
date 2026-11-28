#!/bin/bash
# GPU benchmark on one Markov GPU node: batch size sweep, then the end-to-end comparison.
#
# Submit from the repo root:   sbatch slurm/gpu.sbatch
# Check the GPU partition and GRES names first:  sinfo -o "%P %G %D"
# and edit --partition / --gres below. If no GPU partition is open to students, this
# experiment shrinks to CPU only and the group needs to know (see the status report).

#SBATCH --job-name=vs-gpu
#SBATCH --account=csds438
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# The container is the easiest way to get a CUDA-enabled PyTorch on the node (--nv passes the GPU through).
# Markov has Singularity as a module (no apptainer command). Bind the parent folder so the
# container sees both the repo and ../vs_dataset.
set +u; module load singularity/4.3.1; set -u   # Lmod can trip over set -u
PYTHON="singularity exec --nv --bind $(dirname "$SLURM_SUBMIT_DIR") container/vspipe.sif python"

MEMBER=${MEMBER:-$USER}
DATA=${DATA:-../vs_dataset}
FIELDS=${FIELDS:-"test0 test1 test2 train0 train1 train2"}
TRIALS=${TRIALS:-5}
WEIGHTS=${WEIGHTS:-random}   # set WEIGHTS=path/to/model.pt for the final runs

echo "job $SLURM_JOB_ID on ${SLURMD_NODENAME:-unknown}"
nvidia-smi || true
$PYTHON -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# GPU batch size sweep: where does the GPU saturate, how much goes to transfer.
for BATCH in ${BATCH_LIST:-1 8 32 128 512}; do
    $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS \
        --device cuda --workers 1 --threads 4 --batch "$BATCH" \
        --tile 256 --overlap 16 --weights "$WEIGHTS" --trials "$TRIALS" \
        --experiment gpu_batch --member "$MEMBER"
done

# End to end, best CPU setting versus best GPU setting, same node, file I/O included.
# Fill in the best CPU threads/batch from the cpu_threads_batch results before running.
# $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS --device cpu --workers 1 --threads 4 --batch 32 \
#     --weights "$WEIGHTS" --trials "$TRIALS" --experiment end_to_end --member "$MEMBER"
# $PYTHON -m vspipe.run --data "$DATA" --fields $FIELDS --device cuda --workers 1 --threads 4 --batch 128 \
#     --weights "$WEIGHTS" --trials "$TRIALS" --experiment end_to_end --member "$MEMBER"
