# Trained U-Net checkpoint (Somesh), for the shared vspipe pipeline

`model.pt`, sha256 `507153e124122063e823fce57ffe9abe43f4ddf7b2ea11cc8dc55f5cb8394230`
(model_state = trained). It was written with `vspipe.model.save_checkpoint` (keys `config`, `state_dict`, BatchNorm buffers included) and needs no code changes to load.

```python
from vspipe.model import load_checkpoint
model = load_checkpoint("model.pt", map_location="cpu")   # strict, eval mode
```
```bash
python -m vspipe.run --weights path/to/model.pt --fields test0 test1 test2 train0 train1 train2 ...
```

* Architecture: the default `UNet`, 13 -> 2, base_width 16, depth 2, 118,818 parameters.
* Input: z planes 0..12, uint8, into `run_tiles` (which normalizes by /255 once).
* Output: float32 in [0, 1]; channel 0 is green (neurons), channel 1 is blue (nuclei).
* Geometry: tile 256, overlap 16, the same as validation.
* Check after copying: `fixed_input_uint8.npy` through `run_tiles(model, x, cpu, 1)` must equal `expected_output_float32.npy` within 1e-5. A fresh-process reload on the training machine gave max difference 0.0 (`handoff.json`).

## How it was trained

* Data: vs_dataset at commit 32374a4, 25 fields, all 375 PNGs validated and hashed (`data_manifest.json`).
* Split: optimization on train0..train18, validation on train19..train21. The test fields test0..test2 were never used for training or selection.
* Settings: seed 438, Adam, MSE loss, 256 crops with flips, batch 4, 16 crops per field per epoch.
* Two candidates were declared and chosen by validation MSE only (`selection_protocol.md`):
  * A, the handoff baseline (lr 1e-3, patience 5): validation MSE 0.00601.
  * B (lr 3e-4, up to 40 epochs, patience 10): validation MSE 0.00446, selected. Best epoch 17 of 27, early stopped.
* Hardware: one GPU through the MPS backend, about 43 s per epoch.
* Records: `log.jsonl`, `run_manifest.json` (code file hashes, versions) and `invocations.jsonl`.

## Test quality (three test fields, evaluated once, after the checkpoint was frozen)

Scores are computed on unquantized float predictions through `metrics.predict_field` and `score`. SSIM is 2D per channel with data_range 1.0 (scikit-image 0.26.0, win 7, no Gaussian weighting, sample covariance). Values are means over the three fields:

| source | MSE green | MSE blue | SSIM green | SSIM blue |
|---|---|---|---|---|
| this checkpoint | 0.00828 | 0.00429 | 0.657 | 0.851 |
| constant training-mean baseline (not a model) | 0.01577 | 0.01589 | 0.578 | 0.638 |
| dataset's own PREDICTED images (original ISL model, not ours) | 0.00501 | 0.00229 | 0.778 | 0.925 |

Per-field rows are in `test_evaluation/quality_fields.csv`, the six-row long form is in `quality_long.csv`, and the panels are in `test_evaluation/panels/`.

## Limitations

* The model places nuclei well. Neurites come out faint or missing, and the brightest nuclei are too dim and soft.
* All predictions show a faint checkerboard texture, which comes from the shared model's transposed-convolution upsampling.
* Tile seams are not visible in the panels, but they are measurable. On a 1024x1024 validation crop, the difference between direct and tiled inference averaged 0.0015 near stitched core boundaries, against 0.00005 elsewhere (max 0.052). The 16 px halo does not cover the full receptive field.
* Validation MSE was noisy from epoch to epoch, with spikes mostly in the blue channel.
* Three test fields do not support any clinical accuracy claim.
