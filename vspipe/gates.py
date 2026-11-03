"""One-crop learning gate on real training data (a diagnostic, not generalization evidence).

Trains the exact default U-Net on ONE fixed crop of one training field for at most 200 steps,
in train mode, and checks:
  * loss is finite every step, gradients are finite every step, parameters changed
  * loss fell by at least 50 percent (unless the initial loss was already near zero)
  * the saved model, in eval mode with its BatchNorm running buffers, also fits that crop
  * a fresh Python process reloads the checkpoint strictly and reproduces a fixed input (atol 1e-6)

    python -m vspipe.gates --data ../vs_dataset --out-dir gates/one_crop

Only a train-split field is allowed; test fields are refused.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .data import DEFAULT_DATA_DIR, find_fields, load_brightfield, load_fluorescence, normalize
from .model import UNet, save_checkpoint
from .preflight import run_preflight, sha256_file

NEAR_ZERO_LOSS = 1e-4
REQUIRED_REDUCTION = 0.5
REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="one fixed crop learning gate on a training field")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--field", default="train0")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for the evidence")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=438)
    parser.add_argument("--allow-partial-dataset", action="store_true", help="synthetic fixtures only")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir.resolve()  # the fresh-process check runs with cwd=out_dir
    if not 1 <= args.steps <= 200:
        raise ValueError("--steps must be between 1 and 200 (the gate is bounded)")
    if args.out_dir.exists():
        raise FileExistsError(f"{args.out_dir} exists; use a new directory")

    fields = find_fields(args.data.resolve())
    field = fields[args.field]
    if field.split != "train":
        raise ValueError(f"{args.field} is a {field.split} field; the gate uses training data only")
    _, reports, _ = run_preflight(args.data.resolve(), [field.id], args.crop, not args.allow_partial_dataset)
    height, width = reports[0]["height"], reports[0]["width"]
    y0, x0 = (height - args.crop) // 2, (width - args.crop) // 2  # fixed central crop, no flips
    stack, target = load_brightfield(field), load_fluorescence(field)
    x = torch.from_numpy(normalize(stack[None, :, y0 : y0 + args.crop, x0 : x0 + args.crop]))  # normalized once
    y = torch.from_numpy(normalize(target[None, :, y0 : y0 + args.crop, x0 : x0 + args.crop]))

    torch.manual_seed(args.seed)
    model = UNet().train()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses, grads_finite = [], True
    for _ in range(args.steps):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        grads_finite &= all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        optimizer.step()
        losses.append(loss.item())
    params_changed = all(not torch.equal(initial[k], v) for k, v in model.named_parameters())
    buffers_changed = any(not torch.equal(initial[k], v) for k, v in model.state_dict().items() if "running" in k)

    model.eval()
    with torch.inference_mode():
        prediction = model(x)
        eval_loss = torch.nn.functional.mse_loss(prediction, y).item()
        eval_range = (float(prediction.min()), float(prediction.max()))

    args.out_dir.mkdir(parents=True)
    with open(args.out_dir / "one_crop_curve.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "train_mode_mse"])
        writer.writerows(enumerate(losses, start=1))
    checkpoint = args.out_dir / "gate_model.pt"
    save_checkpoint(model, checkpoint)
    np.save(args.out_dir / "fixed_input.npy", x.numpy())
    np.save(args.out_dir / "expected_output.npy", prediction.numpy())
    code = (f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import numpy as np, torch; "
            "from vspipe.model import load_checkpoint; "
            f"m = load_checkpoint({str(checkpoint)!r}, map_location='cpu'); assert not m.training; "
            f"y = m(torch.from_numpy(np.load({str(args.out_dir / 'fixed_input.npy')!r}))); "
            f"np.save({str(args.out_dir / 'fresh_process_output.npy')!r}, y.detach().numpy())")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=args.out_dir)
    fresh = np.load(args.out_dir / "fresh_process_output.npy")
    max_diff = float(np.abs(fresh - prediction.numpy()).max())

    near_zero = losses[0] < NEAR_ZERO_LOSS
    reduced = losses[-1] <= REQUIRED_REDUCTION * losses[0]
    result = {
        "field": field.id, "well": field.well, "crop": [y0, x0, args.crop], "steps": len(losses), "lr": args.lr, "seed": args.seed,
        "start_loss": losses[0], "end_loss": losses[-1], "reduction": 1 - losses[-1] / losses[0],
        "eval_mode_loss_after_training": eval_loss, "eval_output_range": eval_range,
        "losses_finite": bool(np.all(np.isfinite(losses))), "gradients_finite_every_step": bool(grads_finite),
        "parameters_changed": bool(params_changed), "batchnorm_buffers_changed": bool(buffers_changed),
        "criterion": f"end <= {REQUIRED_REDUCTION} * start unless start < {NEAR_ZERO_LOSS}",
        "fresh_process_max_abs_diff": max_diff, "fresh_process_atol": 1e-6, "checkpoint_sha256": sha256_file(checkpoint),
        "torch": torch.__version__,
    }
    result["passed"] = bool(result["losses_finite"] and grads_finite and params_changed and buffers_changed
                            and (near_zero or reduced) and eval_loss <= max(REQUIRED_REDUCTION * losses[0], NEAR_ZERO_LOSS)
                            and 0.0 <= eval_range[0] and eval_range[1] <= 1.0 and max_diff <= 1e-6)
    (args.out_dir / "one_crop_gate.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print("GATE", "PASSED" if result["passed"] else "FAILED")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
