# Discovery (environment check)

Recorded 2026-11-02. Everything below was observed by running a command on the training machine.

## Repository
* origin https://github.com/zeynepbastas/virtual-staining-hpc, `main` at 4124da8 (same commit the handoff inspected), no open work of mine on `main`
* my branch `somesh/training`, uncommitted, nothing pushed
* real model contract confirmed in `vspipe/model.py`: UNet 13->2, base_width 16, depth 2, DoubleConv (3x3 conv bias=False, BatchNorm2d, inplace ReLU, twice), MaxPool2d(2), ConvTranspose2d(2,2), 1x1 conv + Sigmoid, 118,818 parameters
* checkpoint keys `config`, `state_dict`; `load_checkpoint` uses weights_only=True and strict load
* baseline tests before my changes: 25 passed (9 s)

## Dataset
* vs_dataset tarball for commit 32374a45627bd417cdd7e363f4ccfcde0250d91a (the `git ls-remote` HEAD at download time), gzip test OK, 375 PNGs, extracted to `csds438/vs_dataset` (9.2 GB on disk), no symlinks
* 25 fields, 22 train + 3 test, 15 files each; id to well mapping equals the README exactly (`evidence/field_list.txt`)
* independent preflight of all 25 fields passed in about 18 s, no warnings (`evidence/preflight_all25.txt`, `evidence/data_manifest_all25.json`, digest edba9449...bd41):
  every PNG decodes as uint8 RGB, 13 numeric z planes 0..12, brightfield RGB channels identical in every plane, target is ORIGINAL MAXPROJECT, all 15 files of a field share one size, one acquisition identity per well, red fluorescence empty in every field
* image sizes differ between fields: heights 1870 or 1934, widths 2574 or 2638 (all >= 256)
* fluorescence background is not zero: per-field mean of both channels is about 63 of 255 (range 62.9 to 64.5 across all 25 fields); a constant predictor therefore already scores well on MSE, which is why the frozen evaluation compares against a training-mean baseline

## Local machine
* Python 3.13.0, torch 2.15.0 (CPU and MPS available), numpy 2.5.4, scikit-image 0.26.0, Pillow 13.0.0 (`evidence/pip_freeze.txt`)
* requirements.txt lists minimum versions only; these are the versions that ran here
