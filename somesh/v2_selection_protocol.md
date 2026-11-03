# v2 selection protocol (written 2026-11-02, before any v2 training run)

Somesh asked for two tracks and allowed one final test look. Design reasons are in `v2_literature_notes.md`.
v1 (`runs/candidateB_lr3e-4_seed438`, sha 507153e1...) stays the official, already-evaluated result and is not changed.

## Common to every candidate (fixed now)
* Data and split are the same as v1: optimization on train0..18, validation on train19..21. Test fields are not used until the final look below.
* seed 438, Adam (betas 0.9/0.999), batch 8, crop 256, 32 crops per optimization field per epoch (608 per epoch).
* Augmentation: paired flips and quarter turns (`--rot90`).
* Schedule: cosine from lr 1e-3 to 1e-5 over the planned epochs (`--lr-schedule cosine --min-lr 1e-5`). Patience equals the epoch count, so the full schedule always runs.
* Weights: EMA 0.999 with warm-up (`--ema 0.999`). The EMA weights are validated and saved; the raw weights are validated too and logged.
* Hardware: whole training set cached (`--cache-fields 19`, about 1.5 GB), GPU through the MPS backend (`--device mps`).
* The best epoch is chosen by mean-over-fields validation MSE, as in v1.

## Candidates (no others will be added after seeing results)
| id | track | model | loss | epochs | planned crops | estimated time |
|---|---|---|---|---|---|---|
| S1 | same-size (team drop-in) | UNet 16/2, 118,818 params | MSE | 300 | 182,400 | ~1.3 h |
| S2 | same-size (team drop-in) | UNet 16/2 | L1 (Zhao et al. 2017) | 300 | 182,400 | ~1.3 h |
| L1 | quality model | UNet 32/3, 1,929,922 params | MSE | 150 | 91,200 | ~2 h |
| L2 | quality model | UNet 64/3, 7,705,986 params | MSE | 100 | 60,800 | ~3.2 h |

The epoch counts fit the overnight budget, based on the measured cached throughput (`evidence/v2pilot2_*.txt`).

## Selection and the final test look
1. Same-size track: the winner is whichever of S1 and S2 has the lower best validation MSE. It counts as an improvement over v1 only if it also beats v1's validation MSE of 0.004464.
2. Quality track: the winner is whichever of L1 and L2 has the lower best validation MSE.
3. The final look scores each track winner once on test0..2 through `vspipe.frozen_eval` (CPU, floats, tile 256 / overlap 16, `--reference`). It is reported as the second evaluation of these test fields. The results go in MODELS.md next to v1 and Google ISL, whatever they show. No retuning afterwards.
4. Seam check (direct vs tiled on train19) and the `vspipe.run` PNG check are repeated for each winner. The deeper models have a larger receptive field than the 16 px halo covers, so seams are expected to grow.
5. If a run fails, its records are kept and the failure is reported. It gets at most one resume within the remaining budget.

## Addendum (2026-11-02, before any v2 test look): Pearson correlation
* Pearson r is a secondary metric, reported next to MSE and SSIM. It does not decide the winner.
* It is computed by `vspipe/correlation.py`, as in Christiansen et al. 2018: scipy pearsonr over 1,000,000 random pixel locations per field and channel (seed from the run), plus the correlation over all pixels.
* Validation: after each candidate finishes, from its selected checkpoint, on train19..21.
* Test: only after that candidate's frozen evaluation has finished, from the predictions it saved (`--predictions-dir`). The script refuses otherwise.
* Undefined values (a constant prediction) are recorded as null, and the mean is null if any field is null.
* Reference point, v1 on validation (`evidence/pcc_validation_v1`): green 0.79, blue 0.91.
