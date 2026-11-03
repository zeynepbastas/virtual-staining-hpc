# STATUS (Somesh), updated 2026-11-02, final

Every result below was produced by a command that ran with exit code 0. The outputs are in `somesh/evidence/` or `somesh/runs/`.

## Final deliverable
`somesh/handoff/`: `model.pt` (sha256 507153e1...4230), contract, load example, fixed input/output check, run records, test evaluation, panels and README.
Test quality, mean over test0..2:
* this model: MSE green 0.00828, blue 0.00429; SSIM green 0.657, blue 0.851
* constant baseline: MSE 0.0158 (both channels)
* dataset's ISL predictions (not ours): MSE green 0.00501, blue 0.00229

## Checklist against the handoff
| handoff item | done | evidence |
|---|---|---|
| repo at 4124da8, own branch, shared modules untouched | yes | `git status` (only train.py, a one-line change to test_train.py, new files) |
| dataset commit 32374a4, 375 PNGs, mapping equals README | yes | `evidence/field_list.txt` |
| independent preflight of every PNG; per-channel min/max/mean printed; hashes | yes | `evidence/preflight_all25.txt`, `data_manifest_all25.json` |
| 19/3 split, test isolation asserted in code | yes | `evidence/train_dry_run.txt`, tests |
| trainer: dry run, argument checks, bounded lazy paired crops, weighted train MSE, early stopping, atomic best, separate resume, unique run dir, JSONL log, nulls for missing values | yes | `vspipe/train.py`, tests |
| acceptance gates (shapes, gradients, BatchNorm, one-crop learning, fresh CPU reload, tiler boundaries, metrics) | yes | `evidence/one_crop_gate/` (passed on real data), 116 tests |
| pilot before the full run | yes | `runs/pilot_cpu_seed438`, `runs/pilot_mps_seed438` |
| training run(s), terminal state verified | yes | `runs/final_seed438` (A, early_stopped), `runs/candidateB_lr3e-4_seed438` (B, early_stopped) |
| checkpoint chosen on validation only, protocol written before test | yes | `evidence/selection_protocol.md` |
| frozen test evaluation, once, floats, SSIM settings, baseline, labelled reference | yes | `runs/candidateB_lr3e-4_seed438/frozen_eval/`, `frozen_eval_record.json` |
| panels inspected (3 fields, main and close-ups) | yes | findings in handoff README "Limitations" |
| direct vs tiled seam check (validation field) | yes | `evidence/direct_vs_tiled_train19/` (incl. `interior_summary.txt`) |
| one field through the existing `vspipe.run` pipeline | yes, train19 | `evidence/vspipe_run_train19.txt`, `evidence/pipeline_png_train19/` (PNG within quantization of float) |
| handoff: checkpoint, checksum, load example, fixed input/output, records | yes | `somesh/handoff/` |
| independent code reviews | 2 rounds, 15 defects found, all fixed with regression tests | tests/test_training_audit.py, test_frozen_eval.py |

## Tests
116 passed, exit 0 (`evidence/pytest_full.txt`).

## Not done / open
* Nothing committed or pushed. To share: commit the code on `somesh/training` and `results/raw/somesh/`, then open a PR. Hand over `somesh/handoff/model.pt` directly, because checkpoints are gitignored.
* Shared-module observations for their owners, not changed:
  * `data.read_channel` mis-slices a grayscale PNG.
  * `run.py` writes 0 instead of null for unmeasured CPU timings.
  * `parallel.TilePool` sets OMP_NUM_THREADS in the parent process.
* Final trained-model timing runs belong to the teammates' harness and were not run here. The one `vspipe.run` timing row (train19, 1 trial) is a check, not a benchmark.
* The 8.1 GB download tarball in `csds438/_dl/` can be deleted.

## Active jobs
None.

## v2 results (final look, 2026-11-03)
Selection by validation MSE, fixed in somesh/v2_selection_protocol.md before any test look.
Same-size winner: S1 (validation MSE 0.002986; S2 0.003122). Quality winner: L2 (0.0023697; L1 0.0023737, a margin within run-to-run noise).

Test fields, mean over test0..2 (scored once):
- v1 handoff model: MSE green 0.00828, blue 0.00429; SSIM 0.657, 0.851; Pearson not computed at the time
- v2 S1: MSE 0.00550, 0.00250; SSIM 0.740, 0.910; Pearson green 0.811, blue 0.920
- v2 L2: MSE 0.00461, 0.00216; SSIM 0.777, 0.928; Pearson green 0.843, blue 0.931
- Google ISL (reference predictions, not ours): MSE 0.00501, 0.00229; SSIM 0.778, 0.925; Pearson green 0.841, blue 0.928

L2 is better than ISL on MSE in every field and channel, and on blue SSIM in every field. On green SSIM it is tied. On Pearson it is about equal, with small margins. Three test wells, one training seed, no significance test: treat these as ties, not as a clear win.

Seam check (train19, 1024 px crop, direct vs tiled): S1 mean difference 0.00071 (0.0023 near core boundaries, 0.00066 elsewhere); L2 0.0017 (0.0056 near boundaries, 0.0016 elsewhere). The deeper model's seams are about 3.5 times stronger than the rest of the image, which is consistent with its receptive field being larger than the 16-pixel halo.
PNG check (vspipe.run output vs float prediction): passed for both, max difference within half a gray level.

Evidence: somesh/evidence/pcc_test_*, pcc_test_reference_isl.txt, seam_*, png_*, final_look_*. Frozen evaluations are in somesh/runs/v2_S1/frozen_eval and somesh/runs/v2_L2/frozen_eval. Handoff packages: somesh/handoff_v2_S1, somesh/handoff_v2_L2.
