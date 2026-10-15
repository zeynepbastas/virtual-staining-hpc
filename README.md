# virtual-staining-hpc

**CPU and GPU Processing for Scalable Virtual Staining of Microscopy Images**
CSDS 438 (High Performance Data and Computing), Case Western Reserve University, Fall 2026.
Group 1: Somesh Saini, John Feczko, Rachel Boedicker, Zeynep Baştaş.

Fluorescent stains let biologists see structures inside cells, but staining costs time and
money and can kill living cells. Virtual staining predicts the fluorescence image from an
ordinary brightfield image with a model. This project studies the computing side: a tiled,
parallel inference pipeline on one node of the Markov cluster, measured at different worker
counts, tile sizes, batch sizes and on CPU versus GPU, with every stage timed separately.

Everyone in the group runs the **same program with different flags**, and every run writes
rows with the **same CSV columns**, so the analysis does not care who produced the numbers.

## 1. Setup (everyone does this once, on Markov and on your laptop)

```bash
# 1. both repos side by side
git clone https://github.com/zeynepbastas/virtual-staining-hpc.git
git clone https://github.com/DeepTrackAI/vs_dataset.git        # about 10 GB of PNGs
cd virtual-staining-hpc

# 2. python environment (laptop: any Python 3.10+; Markov: module load Python first)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. check that everything works (no dataset needed for the tests)
python -m pytest -q

# 4. check that the dataset is found and see the field ids
python -m vspipe.data --list --data ../vs_dataset
```

The dataset path defaults to `../vs_dataset`; override it with `--data PATH` or the
`VS_DATA` environment variable. The dataset is never copied into this repo.

Field ids are assigned in sorted well order inside each split, so they are stable as long
as everyone has the full dataset: `test0..test2` are wells r03c04, r03c06, r03c07 and
`train0..train21` are the 22 training wells. The benchmark set is `test0 test1 test2
train0 train1 train2`.

## 2. Run the pipeline

```bash
python -m vspipe.run --data ../vs_dataset --fields test0 \
    --device cpu --workers 1 --threads 4 --batch 32 \
    --tile 256 --overlap 16 --weights random --trials 5 \
    --experiment smoke --member yourname
```

What happens for every field, in order, each stage timed on its own:

| stage | what it does | column |
|---|---|---|
| read | load the 13 brightfield PNGs (one channel each) | `t_read` |
| tile | cut the 13 x H x W stack into 256 x 256 tiles with 16 px overlap | `t_tile` |
| process | model forward pass; on a GPU the copies to and from the device are timed separately | `t_process`, `t_h2d`, `t_d2h` |
| reassemble | write the tile centers back into a 2 x H x W image | `t_reassemble` |
| write | save the predicted fluorescence as a PNG under `results/images/` | `t_write` |
| total | wall clock from the start of read to the end of write | `t_total` |

One row per field per trial goes to `results/raw/<member>/<slurm job id>.csv` (or
`local_<timestamp>.csv` outside Slurm). The reported value for anything is the **median
over trials**; `python -m vspipe.analyze` computes it.

Before the timed trials there is one untimed warm-up pass over the first field (model
warm-up, worker start-up, file cache), so all reported numbers are warm-cache numbers.
`--no-warmup` gives the cold behavior if you want to measure it.

### Flags by experiment

| who | experiment | flags that change | fixed |
|---|---|---|---|
| John | strong scaling | `--workers 1 2 4 8 16 24` (and a Slurm job array variant) | `--threads 1 --batch 32 --tile 256 --overlap 16` |
| Rachel | tiling and I/O | `--tile 128 256 512`, `--overlap` | `--workers 8 --threads 1 --batch 32` |
| Zeynep | inside one process | `--threads 1 2 4 8 24` x `--batch 1 8 32 128` | `--workers 1` |
| Zeynep | GPU batch size | `--device cuda --batch 1 8 32 128 512` | `--workers 1` |
| Zeynep | end to end | best CPU setting vs best GPU setting, `--weights model.pt` | 6 fields, I/O included |

Rules that keep the numbers comparable:

* `--workers N` with N > 1 uses a Python process pool (`concurrent.futures`) on CPU only.
  Each worker gets `--threads` PyTorch threads (default 1). 24 workers x 1 thread is the
  intended scaling run; anything above 1 thread per worker oversubscribes a 24-core node and
  the harness prints a warning.
* For multi-worker runs `t_process` is the wall time of the whole parallel map, including
  sending tiles to the workers and results back. That cost is part of the method.
* `--weights random` gives a random-weight copy of the U-Net with a fixed seed. It does the
  same arithmetic as a trained model, so timings are identical; only the pictures are
  garbage. The trained checkpoint is used for the final end-to-end runs and all quality
  numbers.
* GPU timing uses warm-up batches and `torch.cuda.synchronize()` around every timed region.
* Never edit a CSV by hand, never delete rows, and keep the `slurm-<jobid>.out` files.
  Every number in the paper must be traceable to a job output.

### Results layout

```
results/
  raw/<member>/<jobid>.csv    one file per job per person (committed)
  images/<member>/<experiment>/<field>.png   predicted images (not committed)
  summary_fields.csv, summary_configs.csv, figures/   made by vspipe.analyze (not committed)
  quality.csv                 made by vspipe.metrics (not committed)
```

Commit your own `results/raw/<you>/` files only; that is what keeps git conflict-free.

## 3. Run on Markov

```bash
sinfo -o "%P %G %D"                      # partition names and GPU resources
apptainer build container/vspipe.sif container/vspipe.def    # once; PyTorch + CUDA + our deps
sbatch slurm/cpu.sbatch                  # 24 CPUs, loops over worker counts
sbatch slurm/gpu.sbatch                  # one GPU, loops over batch sizes
```

Edit the `--partition` lines in the sbatch files to match `sinfo`, and the loops to match
your experiment. The environment variables `MEMBER`, `DATA`, `FIELDS`, `TRIALS` and
`WEIGHTS` can be set on the `sbatch` command line, for example
`MEMBER=john TRIALS=3 sbatch slurm/cpu.sbatch`.

## 4. Analysis, quality and figures

```bash
python -m vspipe.analyze                      # medians, speedup, efficiency, I/O share, figures
python -m vspipe.metrics --reference          # dataset's own predictions vs truth (baseline)
python -m vspipe.metrics --weights checkpoints/model.pt      # our model on the 3 test fields
python -m vspipe.metrics --images results/images/zeynep/end_to_end
```

Quality metrics are mean squared error and structural similarity (scikit-image) against the
real fluorescence image, on the 3 test fields only, which are never used for training or
validation.

## 5. Model and training

`vspipe/model.py` defines the one U-Net everyone uses: 13 input channels (one per z plane),
2 output channels (green neurons, blue nuclei), `base_width` 16 and `depth` 2 by default.
Checkpoints are written with `save_checkpoint` and carry their own architecture config, so
`load_checkpoint(path)` always rebuilds the right network.

`vspipe/train.py` is a small reference training script that shows the contract (train on
`train*` fields, validate on held-out training fields, save with `save_checkpoint`). Somesh
owns the real training; a training script should import `vspipe.data`, `vspipe.tiling` and
`vspipe.model` rather than keep its own copies, so the checkpoint loads here unchanged.

## 6. Repository layout

```
vspipe/          the package (one module per pipeline stage, see vspipe/__init__.py)
tests/           pytest suite, runs without the dataset in about 15 seconds
slurm/           cpu.sbatch, gpu.sbatch
container/       vspipe.def (Apptainer/Singularity definition)
results/raw/     everyone's CSV rows
```

## 7. Data and citation

Dataset: [DeepTrackAI/vs_dataset](https://github.com/DeepTrackAI/vs_dataset) (Apache 2.0),
a copy of the `Rubin/scott_1_0` condition of Google's In Silico Labeling dataset. 25 fields
of view of human motor neurons (22 train, 3 test), each with 13 brightfield focal planes,
one fluorescence image and one reference prediction, 2574 x 1934 pixel RGB PNGs.

Please cite the dataset and the paper if you use this code:

* Google Research. *In Silico Labeling: Predicting Fluorescent Labels in Unlabeled Images.*
  GitHub, 2018. https://github.com/google/in-silico-labeling
* Christiansen E. et al. *In silico labeling: predicting fluorescent labels in unlabeled
  images.* Cell 173(3): 792-803 (2018). https://doi.org/10.1016/j.cell.2018.03.040

## License

MIT (see `LICENSE`).
