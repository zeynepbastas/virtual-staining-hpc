# Somesh: U-Net for virtual staining (CSDS 438, Group 1)

This folder holds my part of the project: training the small U-Net that the group's pipeline uses, evaluating it on held-out data, and handing the checkpoint over. It also covers a second, larger model (v2) trained to see how far the architecture can go.

Training used PyTorch's MPS backend on a single GPU. Nothing has been pushed to the shared repository.

## Summary

- The first model (v1, the "handoff model") has the group's shared architecture: 118,818 parameters, base width 16, depth 2. Its test-set error is about 0.0083 (green) and 0.0043 (blue) mean squared error.
- The v2 quality model (L2) has base width 64, depth 3, about 7.7 million parameters. On the three test wells it is slightly better than Google's published In Silico Labeling (ISL) model on mean squared error, in every well and both channels. On Pearson correlation it is roughly tied. The margins are small: three test wells, one training seed, and no significance test. Treat it as parity, not a clear win.
- The same-size v2 model (S1) is a drop-in replacement for the handoff model. It is better than v1 on validation and on test, but not as good as L2.
- Test values exist for only three runs (the v1 handoff, S1 and L2) plus Google's published predictions. Run A, S2 and L1 were not scored on the test wells. See "Open decisions".

## Results

Mean over the three validation fields (train19, train20, train21) and the three test fields (test0, test1, test2). Pearson r uses 1,000,000 random pixels per field and channel, seed 438, as in Christiansen et al. (2018). MSE is averaged over channels.

| Model | Loss | Parameters | Validation MSE | Val r green | Val r blue | Test MSE green | Test MSE blue | Test r green | Test r blue |
|---|---|---|---|---|---|---|---|---|---|
| v1 run A (lr 1e-3, stopped at epoch 8) | MSE | 118,818 | 0.006012 | 0.710 | 0.885 | not scored | not scored | not scored | not scored |
| v1 handoff (run B, lr 3e-4, best epoch 17) | MSE | 118,818 | 0.004464 | 0.790 | 0.911 | 0.00828 | 0.00429 | 0.716 | 0.877 |
| S1 same size (v2, 300 epochs) | MSE | 118,818 | 0.002986 | 0.858 | 0.946 | 0.00550 | 0.00250 | 0.810 | 0.920 |
| S2 same size, L1 loss | L1 | 118,818 | 0.003122 | 0.852 | 0.946 | not scored | not scored | not scored | not scored |
| L1 width 32, depth 3 | MSE | 1,929,922 | 0.002374 | 0.885 | 0.959 | not scored | not scored | not scored | not scored |
| L2 width 64, depth 3 (v2 quality) | MSE | 7,705,986 | 0.002370 | 0.886 | 0.959 | 0.00461 | 0.00216 | 0.843 | 0.931 |
| Google ISL (reference, not ours) | cross-entropy | not ours | not applicable | not applicable | not applicable | 0.00501 | 0.00229 | 0.841 | 0.928 |

Other reference points on the test wells:
- A flat image at the training-set average brightness: MSE 0.01577 (green), 0.01589 (blue). That baseline's Pearson r is undefined because it has zero variance.
- Test SSIM (mean of green and blue, averaged over the three wells): v1 handoff 0.754, S1 0.825, L2 0.852, Google ISL 0.851. These come from the frozen evaluation summaries.

The Google ISL model scores 0.0022 mean validation MSE, but that number is not a fair comparison. Its published training set uses the same 22 training wells as our validation fields, so only the test wells compare fairly. Table 1 of the Christiansen paper lists the same split for the Rubin motor-neuron condition.

## Figures

All figures are in `figures/`, as PDF and PNG. They are typeset with LaTeX where possible.

![Training curves for all six runs](figures/training_curves.png)

`training_curves` (script `scripts/make_training_curves.py`): training MSE, validation MSE, and validation SSIM per epoch for every run. Circles mark the chosen epoch. The script checks that the chosen epoch is the validation minimum in the log. Data: `training_curves.csv`, `training_summary.csv`.

![Pearson and MSE table](figures/pearson_table.png)

`pearson_table` (script `scripts/make_pearson_table.py`): the results table above, typeset with LaTeX.

![Model size against accuracy and time](figures/fig_tradeoff.png)

`fig_tradeoff` (script `scripts/make_paper_figures.py`): validation MSE and time per 1,000 training crops, against parameter count. The v1 runs used batch 4 and the v2 runs batch 8, so the time comparison is only rough.

![Per-field test results](figures/fig_per_field_test.png)

`fig_per_field_test`: test MSE (green and blue) and SSIM for each test well. Compares the flat baseline, the v1 handoff, S1, L2 and Google ISL.

![Averaged versus raw weights](figures/fig_ema_vs_raw.png)

`fig_ema_vs_raw`: validation MSE per epoch for the four v2 runs. The raw (not averaged) weights swing by up to a factor of ten while the learning rate is high. That is why the averaged weights are the ones validated and saved.

![Intensity heatmap for L2 on the test wells](figures/fig_heatmap_L2_test.png)

`fig_heatmap_L2_test`: true against predicted intensity for L2 on the test wells, in 0.1 bins, in the style of Christiansen et al. 2018 Figure 4B. This is a visualization of the predictions already scored in the final look, not a new evaluation. Counts: `heatmap_L2_test_counts.csv`.

`figures/README.md` has the same descriptions. `figures/paper_figures_data.csv` has the numbers behind the tradeoff and per-field figures.

## What is in this folder

- `STATUS.md`: a running log of what was done, with the evidence file for each step.
- `PROJECT_CONTEXT.md`: the short project summary and the rules that outrank speed.
- `discovery.md`: what was checked on the machine and in the dataset before training.
- `v2_literature_notes.md`: what the papers say about the architecture, loss and training recipe, with sources.
- `v2_selection_protocol.md`: the candidates, budgets and selection rules, written down before any v2 result was known. An addendum adds Pearson as a secondary metric.
- `evidence/`: pilot timings, preflight manifests, the one-crop learning gate, seam checks, PNG checks, Pearson reports, and the selection protocol for v1.
- `handoff/`: the v1 handoff package. It has the README for teammates, `best.json`, the data manifest, run manifest, logs, the fixed-input check, and the frozen test evaluation with panels.
- `handoff_v2_S1/`, `handoff_v2_L2/`: the same packages for the two v2 winners. Each includes its contract and reload check. The `model.pt` file in each is ignored by git. Send it directly to teammates.
- `figures/`: the figures and their data.
- `scripts/`: the scripts that make the training curves, the Pearson table and the results figures.
- `runs/`: every training run (logs, checkpoints, frozen evaluations). About 4.8 GB, so it is excluded from git.

Code lives in the repository itself: `vspipe/train.py` (trainer, with the new v2 options `--lr-schedule`, `--rot90`, `--ema`, `--loss`), `vspipe/preflight.py`, `vspipe/frozen_eval.py`, `vspipe/gates.py`, `vspipe/checks.py`, `vspipe/correlation.py`. Tests are in `tests/`.

## Method and protocol

Data: the `vs_dataset` copy at commit 32374a45627bd417cdd7e363f4ccfcde0250d91a, 25 fields, 375 PNG files. The preflight checks every file (RGB, sizes, z order, identical brightfield channels, one target per well) and records a SHA-256 for each. Full manifest: `evidence/data_manifest_all25.json`.

Split: the 22 training wells are split into 19 for optimization (train0 to train18) and 3 for validation (train19 to train21). The test wells (test0, test1, test2) are never read during training or selection. The trainer asserts this in code, and a test checks it.

Training: seed 438, Adam, MSE loss by default, 256-pixel crops with flips (and quarter turns in v2). Validation runs on whole fields through the shared tiler (tile 256, overlap 16). Early stopping and checkpoint choice use validation MSE only.

Selection:
1. v1 candidates A and B were declared up front in `evidence/selection_protocol.md`. B won on validation (0.00446 vs 0.00601).
2. v2 candidates were declared in `v2_selection_protocol.md` before any v2 result existed. S1 beat S2 on validation (0.002986 vs 0.003122). L2 beat L1 on validation by a margin of 0.2%, within noise.
3. Test fields were scored once, for the selected models only: v1 handoff (B), S1 and L2. The frozen evaluation checks the checkpoint hash and refuses a second run. The training script refuses to resume a run after its test evaluation.

Evaluation: unquantized float predictions through the shared `predict_field` and `score`. SSIM is 2D per channel, data_range 1.0, scikit-image 0.26.0 defaults (window 7, no Gaussian weights).

Pearson: `vspipe/correlation.py`, using scipy `pearsonr` on 1,000,000 random pixels, as in the paper. On validation it runs from the checkpoint. On test it runs from the predictions saved by the frozen evaluation, so it adds no new inference on test data.

## Reproducing the results

Run these from the repository root (`csds438/virtual-staining-hpc`). The dataset must sit next to the repository as `csds438/vs_dataset`.

Setup:
```bash
curl -fL -o vs_dataset.tar.gz https://codeload.github.com/DeepTrackAI/vs_dataset/tar.gz/32374a45627bd417cdd7e363f4ccfcde0250d91a
mkdir -p ../vs_dataset && tar -xzf vs_dataset.tar.gz -C ../vs_dataset --strip-components=1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q        # 142 tests should pass
```

Data check and manifest:
```bash
python -m vspipe.preflight --data ../vs_dataset --dataset-commit 32374a45627bd417cdd7e363f4ccfcde0250d91a --out somesh/evidence/data_manifest_all25.json
```

Training. Each run writes to a new `somesh/runs/<name>` directory. `--device mps` selects the GPU through PyTorch's MPS backend; use `--device cpu` elsewhere (slower).

```bash
DS=32374a45627bd417cdd7e363f4ccfcde0250d91a

# v1 run A
python -m vspipe.train --data ../vs_dataset --seed 438 --batch 4 --epochs 20 --crops-per-field 16 --patience 5 --lr 0.001 --device mps --dataset-commit $DS --run-dir somesh/runs/final_seed438

# v1 run B (handoff model)
python -m vspipe.train --data ../vs_dataset --seed 438 --batch 4 --epochs 40 --crops-per-field 16 --patience 10 --lr 0.0003 --device mps --dataset-commit $DS --run-dir somesh/runs/candidateB_lr3e-4_seed438

# v2 common settings
V2="--data ../vs_dataset --seed 438 --batch 8 --crops-per-field 32 --cache-fields 19 --device mps --rot90 --ema 0.999 --lr 0.001 --lr-schedule cosine --min-lr 0.00001 --dataset-commit $DS"

python -m vspipe.train $V2 --base-width 16 --depth 2 --epochs 300 --patience 300 --run-dir somesh/runs/v2_S1
python -m vspipe.train $V2 --base-width 16 --depth 2 --epochs 300 --patience 300 --loss l1 --run-dir somesh/runs/v2_S2
python -m vspipe.train $V2 --base-width 32 --depth 3 --epochs 150 --patience 150 --run-dir somesh/runs/v2_L1
python -m vspipe.train $V2 --base-width 64 --depth 3 --epochs 100 --patience 100 --run-dir somesh/runs/v2_L2
```

Test evaluation, once per run and only for the selected models (this is the one look; running it again is refused):
```bash
python -m vspipe.frozen_eval --data ../vs_dataset --run-dir somesh/runs/candidateB_lr3e-4_seed438 --device cpu --reference
python -m vspipe.frozen_eval --data ../vs_dataset --run-dir somesh/runs/v2_S1 --device cpu --reference
python -m vspipe.frozen_eval --data ../vs_dataset --run-dir somesh/runs/v2_L2 --device cpu --reference
```

Pearson, validation (from a checkpoint; fill in the checkpoint path from `best.json`):
```bash
python -m vspipe.correlation --data ../vs_dataset --run-dir somesh/runs/v2_L2 --checkpoint <checkpoint from best.json> --fields train19 train20 train21 --out-dir somesh/evidence/pcc_validation_L2
```

Pearson, test (only after that run's frozen evaluation; uses the saved predictions):
```bash
python -m vspipe.correlation --data ../vs_dataset --run-dir somesh/runs/v2_L2 --predictions-dir somesh/runs/v2_L2/frozen_eval --fields test0 test1 test2 --out-dir somesh/evidence/pcc_test_L2
```

Checks and handoff packages:
```bash
python -m vspipe.checks direct-vs-tiled --data ../vs_dataset --checkpoint <checkpoint> --field train19 --size 1024 --out-dir somesh/evidence/seam_L2_train19
python -m vspipe.checks handoff --checkpoint <checkpoint> --run-dir somesh/runs/v2_L2 --out-dir somesh/handoff_v2_L2
```

Figures:
```bash
python somesh/scripts/make_training_curves.py
python somesh/scripts/make_pearson_table.py
python somesh/scripts/make_paper_figures.py
```

The `--dataset-commit` flag only records the dataset version in the manifest. Keep the machine awake and plugged in during long runs.

## Tests and checks

- 142 unit and integration tests pass (`python -m pytest -q`). They cover data preflight failures, paired crops and flips, the split, resume after a crash, the run lock, the test-field refusals, the frozen evaluation, EMA and cosine schedule, quarter turns, and the Pearson module.
- Three rounds of independent code review found 17 defects in my code (7, then 8, then 2 real ones). All were fixed, and each has a regression test. Notable ones: resuming after a crash could stop training early, a resumed run could overwrite another checkpoint, a failed test evaluation blocked retries, and a second writer could corrupt a run directory.
- One-crop learning gate on real data: loss 0.0629 to 0.00039 in 200 steps, passed. Reload in a fresh process: identical output.
- Direct vs tiled inference on a 1024 px validation crop: see the seam section below.
- Saved PNGs match the float predictions to within half a gray level (vspipe.run check), for S1 and L2.
- Both handoff packages reload in a fresh process with zero difference.

## Seams

Tiled inference uses 256-pixel tiles with a 16-pixel halo, as the group's shared pipeline does. On the validation crop train19 (1024 px), the difference between one forward pass and tiled inference is:

- S1: mean 0.00071 overall, 0.0023 near the tile boundaries, 0.00066 elsewhere.
- L2: mean 0.0017 overall, 0.0056 near the boundaries, 0.0016 elsewhere.

The deeper model's seams are about 3.5 times stronger than the rest of the image. This is consistent with its receptive field being larger than the 16-pixel halo. Any write-up should say so. A larger halo or a different tiling would be the fix, and that is a change to the shared pipeline, so I did not make it.

## Limitations

- Three test wells and one training seed. The L2 versus Google comparison is within noise on most metrics.
- Validation curves are noisy for the v1 runs, and S1 and S2 chose their last epoch. Both were still improving when training ended, so they probably did not converge.
- The v1 handoff's validation error was noisy from epoch to epoch. Early stopping picked epoch 17, and the error at that point is the one reported.
- The v1 runs used batch 4 and the v2 runs batch 8, so timing comparisons across them are rough.
- Timings are for one GPU through the MPS backend, not a cluster.
- The model is a small U-Net with an MSE or L1 loss and no multi-scale structure. Google's model uses multi-scale towers and a per-pixel probability over 256 intensity levels, and it was trained for about 10 million steps. Our runs were about 2,000 to 23,000 steps, so part of the gap is training budget.
- The flat-image baseline has no Pearson correlation (zero variance). It is shown for MSE and SSIM only.
- Results use one dataset (the Rubin motor-neuron condition). Nothing here supports clinical or cross-cell-type claims.

## Open decisions

- Scoring the other models on the test wells. Models A, S2 and L1 have not been scored on test. The protocol reserved the one test look for the selected models. Scoring them now would give a complete table, but it is a second look that the protocol did not plan. Test values would have to be labelled as scored after the choice was made. This doesn't leak training data, and the selected models' numbers don't change, but it is your call.
- The group's timing harness has not been run on the trained model.
- A seam figure for the paper, if you want one.

## Shared-module observations (not changed)

These are in teammates' files. None affects the results here, but they are worth passing on:
- `data.read_channel` returns wrong data for a grayscale PNG (it slices the width axis). The preflight guards the trainer only.
- `run.py` writes 0 instead of null for unmeasured CPU transfer times and tiles per second.
- `parallel.TilePool` sets `OMP_NUM_THREADS` in the parent process and does not restore it.

## Git

Commit the work to the branch `somesh/training` (already checked out). Do not commit `somesh/runs/`, the dataset, or any `.pt` or `.npy` file. The commands below add only the code, notes, tables, figures and small evidence files, and skip the arrays.

```bash
cd "/Users/somesh/Desktop/financial softwares/csds438/virtual-staining-hpc"
git status --short
git add -- vspipe tests somesh results/raw/somesh ':(exclude)somesh/runs' ':(exclude)**/*.npy' ':(exclude)**/*.pt'
git status --short | head -50
git commit -m "Somesh's U-Net training, evaluation and v2 results"
git push -u origin somesh/training
```

Before you push, check two things:
- `origin` is `zeynepbastas/virtual-staining-hpc`, the shared repository. Your account may not have write access to it. If the push is refused, ask Zeynep for access, or push to your own fork (`git remote add myfork <your fork url>`, then `git push -u myfork somesh/training`).
- Never push to `main`.

Checkpoints you want to share (`somesh/handoff_v2_L2/model.pt`, `somesh/handoff/model.pt`) are ignored by git. Send them directly, with the sha256 from each package's `handoff.json`.
