"""Training curves of the selected runs, read from each run's log.jsonl.

Usage (from the repo root): python3 somesh/scripts/make_training_curves.py

Every run in RUNS is read from its own log, and the epoch chosen for the handoff is taken from its
best.json. The script checks that the chosen epoch is the validation minimum in the log, so the
figure can't disagree with the recorded selection. Output goes to somesh/figures/:
    training_curves.pdf and .png  the figure
    training_curves.csv           every plotted value, one row per run and epoch
    training_summary.csv          one row per run: epochs run, stop state, chosen epoch and values
"""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "somesh" / "runs"
OUT = ROOT / "somesh" / "figures"

RUNS = [  # (run directory, label, line style)
    ("final_seed438", "v1 run A (lr 1e-3)", ":"),
    ("candidateB_lr3e-4_seed438", "v1 run B (lr 3e-4), handoff model", "-"),
    ("v2_S1", "S1 same size, MSE", "-"),
    ("v2_S2", "S2 same size, L1", "--"),
    ("v2_L1", "L1 width 32, depth 3", "-."),
    ("v2_L2", "L2 width 64, depth 3", "-"),
]
COLORS = ["#7f7f7f", "#000000", "#0072B2", "#009E73", "#E69F00", "#c0392b"]  # Okabe-Ito based
SELECTED_MARK = {"marker": "o", "ms": 7, "mfc": "none", "mew": 1.4}

try:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    fig_check = plt.figure()
    fig_check.text(0.5, 0.5, r"$x$")
    fig_check.canvas.draw()
    plt.close(fig_check)
except Exception:  # no working LaTeX: fall back to matplotlib's own serif font
    plt.rcParams.update({"text.usetex": False, "font.family": "serif"})
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 1.0, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def read_log(run):
    rows = [json.loads(line) for line in (RUNS_DIR / run / "log.jsonl").read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{run}: empty log")
    return rows


def chosen(run):
    best = json.loads((RUNS_DIR / run / "best.json").read_text())
    status = json.loads((RUNS_DIR / run / "status.json").read_text())
    return best, status


def mean_ssim(row):
    return (row["validation_ssim_green"] + row["validation_ssim_blue"]) / 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    table, summary = [], []

    for (run, label, style), color in zip(RUNS, COLORS):
        rows = read_log(run)
        best, status = chosen(run)
        epochs = [r["epoch"] for r in rows]
        val = [r["validation_mse_mean"] for r in rows]
        minimum_epoch = epochs[val.index(min(val))]
        if minimum_epoch != best["epoch"] or abs(min(val) - best["validation_mse_mean"]) > 1e-12:
            raise AssertionError(f"{run}: log minimum (epoch {minimum_epoch}) differs from best.json (epoch {best['epoch']})")
        selected = next(r for r in rows if r["epoch"] == best["epoch"])
        ema = any("raw_validation_mse_mean" in r for r in rows)

        axes[0].plot(epochs, [r["train_mse"] for r in rows], ls=style, color=color, lw=1.2, label=label)
        axes[1].plot(epochs, val, ls=style, color=color, lw=1.2, label=label)
        axes[2].plot(epochs, [mean_ssim(r) for r in rows], ls=style, color=color, lw=1.2, label=label)
        for ax, value in ((axes[1], best["validation_mse_mean"]), (axes[2], mean_ssim(selected))):
            ax.plot(best["epoch"], value, color=color, **SELECTED_MARK)

        for r in rows:
            table.append({
                "run": run, "label": label, "epoch": r["epoch"], "train_mse": r["train_mse"],
                "validation_mse_mean": r["validation_mse_mean"],
                "validation_mse_green": r["validation_mse_green"], "validation_mse_blue": r["validation_mse_blue"],
                "validation_ssim_mean": mean_ssim(r),
                "raw_validation_mse_mean": r.get("raw_validation_mse_mean", ""),
                "learning_rate": r["learning_rate"], "selected": r["epoch"] == best["epoch"],
            })
        summary.append({
            "run": run, "label": label, "status": status["state"], "epochs_run": len(rows),
            "chosen_epoch": best["epoch"], "chosen_validation_mse": best["validation_mse_mean"],
            "chosen_validation_ssim": mean_ssim(selected), "weights": best.get("weights", "raw"),
            "train_mse_at_chosen": selected["train_mse"], "checkpoint_sha256": best["sha256"],
        })

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Training MSE")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Validation MSE (mean over fields)")
    axes[2].set_ylabel("Validation SSIM")
    for ax, letter in zip(axes, "ABC"):
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.075))
    fig.tight_layout(rect=(0, 0.25, 1, 1), w_pad=1.0)
    fig.text(0.5, 0.012, "Circles: epoch chosen for each run (lowest validation MSE). v2 uses averaged weights.",
             ha="center", fontsize=6.5)

    fig.savefig(OUT / "training_curves.pdf")
    fig.savefig(OUT / "training_curves.png", dpi=200)

    with open(OUT / "training_curves.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with open(OUT / "training_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    for row in summary:
        print(f"{row['label']:34s} {row['status']:12s} epochs {row['epochs_run']:3d}  chosen {row['chosen_epoch']:3d}  "
              f"val MSE {row['chosen_validation_mse']:.5f}  val SSIM {row['chosen_validation_ssim']:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
