# Somesh's contribution: PROJECT_CONTEXT

CSDS 438 Group 1, "CPU and GPU Processing for Scalable Virtual Staining of Microscopy Images".
Somesh trains the small U-Net, evaluates its quality and hands the checkpoint to the shared pipeline.
John does scaling, Rachel preparation and I/O, Zeynep the common pipeline/container and CPU/GPU inference.
The full handoff is `../../CSDS 438 Somesh U-Net Implementation and Claude Terminal Handoff.md`
(outside the repo, in the csds438 folder). This file is the short, persistent version.

## Where things are

| what | path |
|---|---|
| shared repo clone (branch `somesh/training`, based on `main` 4124da8) | `csds438/virtual-staining-hpc` |
| dataset (tarball of vs_dataset commit 32374a4, no `.git`, never written to) | `csds438/vs_dataset` |
| python env | `virtual-staining-hpc/.venv` (`source .venv/bin/activate`) |
| my evidence and docs | `virtual-staining-hpc/somesh/` |
| run directories | `virtual-staining-hpc/somesh/runs/` (git-excluded locally) |

## What I added (all on branch `somesh/training`, nothing pushed)

* `vspipe/preflight.py` independent data validation, per-file sha256, frozen manifest and digest
* `vspipe/train.py` audited trainer (same CLI flags and defaults as before, new flags are additive)
* `vspipe/frozen_eval.py` one-time frozen test evaluation with float outputs, panels, baseline
* `vspipe/gates.py` one-crop learning gate on real data
* `vspipe/checks.py` data panel, direct-vs-tiled seam check, vspipe.run PNG check, handoff package
* `tests/test_training_audit.py`, `tests/test_frozen_eval.py`, `tests/test_gates.py`, `tests/test_checks.py`
* `tests/test_train.py` one line changed: passes `--allow-partial-dataset` (synthetic fixture is not the 25-field set)

Shared modules `model.py data.py tiling.py process.py metrics.py run.py` are unchanged.

## Contract (from the live source)

* `vspipe.model.UNet`: 13 in, 2 out (green neurons, blue nuclei), `base_width=16`, `depth=2`, BatchNorm, ConvTranspose2d, Sigmoid head
* checkpoint: `save_checkpoint` / `load_checkpoint` (keys `config`, `state_dict`), strict, eval mode
* normalize once: training crops/targets via `data.normalize`; `process.run_tiles` takes uint8 and normalizes itself
* tiles 256, overlap 16 (224 core), reflected padding; do not rewrite the tiler
* split: sorted train fields, last 3 (train19..21) validate, first 19 optimize; test0..2 untouched until the frozen evaluation
* PREDICTED reference images are never labels, inputs or selection signals

## Rules that outrank speed

Test fields are never used before the frozen evaluation. Evaluate them once. Do not retune from test numbers.
Every reported number must come from a command that was run. Failures are reported as failures.
No pushes, no team messages, no edits to teammates' files, no Slurm submissions before an approved resource plan.

## Decisions (Somesh, 2026-11-02)

* Training on the GPU through the MPS backend (`--device mps`); frozen evaluation and handoff checks on CPU.
* Baseline settings from the handoff: seed 438, Adam 1e-3, MSE, crop 256, batch 4, 16 crops/field/epoch,
  max 20 epochs, patience 5, validation train19-21, optimization train0-18.
* Run records: the authoritative best checkpoint is `best_epochNNN.pt` named in `best.json`; `best.pt` is a copy.
