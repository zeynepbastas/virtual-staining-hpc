# John: CPU strong scaling, and process pool vs Slurm job array

My part of the project asks two questions about the CPU node:

1. **Strong scaling.** How does the time to process the six benchmark fields change from 1 to
   24 worker processes in a Python process pool?
2. **Pool vs array.** With the same 24 cores, is it faster to run one job with a 24-worker pool
   (fields one after another, each field's tiles split over 24 workers) or a Slurm job array of
   six tasks (one field per task, 4 cores and 4 workers each, all fields at the same time)?

Everything else is the shared pipeline (`vspipe`): tiling, timing and the CSV rows already exist.
What this folder adds is the job array script, the scheduler record, and the analysis.

| file | what it does |
|---|---|
| `../slurm/cpu.sbatch` (existing, `SWEEP=workers`) | pool sweep: 1, 2, 4, 8, 16, 24 workers, experiment `cpu_workers` |
| `../slurm/array.sbatch` | job array: 6 tasks x 4 cores, experiment `cpu_array` |
| `save_sacct.sh` | saves Slurm's submit, start and end times for a job to `results/raw/john/sacct_<id>.txt` |
| `analyze_scaling.py` | speedup, efficiency, Amdahl fit, pool vs array; writes `results/john/` |

Fixed settings for both experiments (group decision): CPU node, `--threads 1 --batch 32
--tile 256 --overlap 16`, random weights, 5 trials, fields `test0 test1 test2 train0 train1 train2`.

## Run it on Markov

```bash
# 0. once: repo and dataset side by side, container built (or Zeynep's .sif copied in)
git pull
python -m vspipe.data --list --data ../vs_dataset      # test0 = r03c04 ... train0 = r02c05
#    (or: singularity exec container/vspipe.sif python -m vspipe.data --list --data ../vs_dataset)

# 1. pool sweep, one job, about 15 minutes of compute
MEMBER=john sbatch --exclusive slurm/cpu.sbatch
#    if --exclusive is rejected on markov_cpu, submit without it and note that in the paper

# 2. job array, six small jobs
MEMBER=john sbatch slurm/array.sbatch

# 3. when both are done (squeue -u $USER shows nothing), save the scheduler record
bash john/save_sacct.sh <pool job id> <array job id>

# 4. keep the logs with the CSVs (*.out is git-ignored, so force-add them like Zeynep did)
mv slurm-<pool job id>.out slurm-<array job id>_*.out results/raw/john/

# 5. analysis (inside the container on Markov, or on a laptop after git pull)
singularity exec container/vspipe.sif python john/analyze_scaling.py
python -m vspipe.analyze --experiments cpu_workers      # the group's standard figures, optional

# 6. commit only my own files
git add slurm/array.sbatch john/ results/john/ results/raw/john/*.csv results/raw/john/sacct_*.txt
git add -f results/raw/john/*.out
git commit -m "john: strong scaling and pool vs array results (jobs <ids>)"
git push
```

## What the analysis writes (`results/john/`)

* `numbers.txt`: every number the write-up needs: stage times at 1 worker, the serial share,
  the Amdahl serial fraction and ceiling, the full scaling table, pool vs array, queue wait.
* `scaling.csv`, `pool_vs_array.csv`, `sacct_summary.csv`: the same as tables.
* `figures/strong_scaling.{png,pdf}`: speedup and efficiency for the whole pipeline and for the
  model step alone, with the ideal line and the Amdahl fit (paper section 3.6, slide 10).
* `figures/pool_vs_array.{png,pdf}`: the two methods as stacked stage times (section 3.6, slide 11).

## Definitions (for section 2.6)

* **T(p)**: sum over the six fields of the median over five trials of `t_total`, the wall
  time from reading the 13 brightfield PNGs to writing the prediction, with p workers.
* **Speedup** S(p) = T(1) / T(p); **efficiency** E(p) = S(p) / p. Reported for the whole pipeline
  and for the model step alone (`t_process`, which includes sending tiles to the workers and back).
* **Serial stages**: read, tile, reassemble and write run in the parent process only.
* **Amdahl fit**: T(p)/T(1) = s + (1 - s)/p, least squares over all p; 1/s is the speedup ceiling.
* **Array compute time**: the slowest task's median `t_total`, valid because the tasks run at the
  same time; `numbers.txt` checks the task start times from `sacct` and warns if they did not.
* **Turnaround**: first submit to last task end from `sacct`, including queue wait.

## Things to state in the paper

* The pool parallelizes only the model step; reading the 13 PNGs per field stays serial in the
  parent. Zeynep's single-process run (job 63371, same node type) spent about 18 of 72 seconds
  reading, so expect the whole-pipeline speedup to level off near 3x while the model step keeps scaling.
* Batch 32 is a cap, not what runs at high worker counts: a field has 108 tiles, so from 4
  workers on each worker gets fewer than 32 tiles (27 at 4, 4 or 5 at 24) and runs one smaller batch.
* The pool ran with `--exclusive` on one node; the array tasks were scheduled separately and may
  share nodes with other jobs. `sacct_summary.csv` lists the nodes.
* Rachel's tiling runs used `class19t` (a GPU node's CPUs), so her 8-worker numbers are from
  different hardware than these.
