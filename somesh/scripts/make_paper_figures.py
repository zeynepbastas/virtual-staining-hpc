"""Results figures for the write-up, built from the runs, logs and evaluation files already on disk.

Usage (from the repo root): python3 somesh/scripts/make_paper_figures.py

Writes to somesh/figures/:
    fig_tradeoff.pdf/.png        validation MSE and seconds per epoch against model size
    fig_per_field_test.pdf/.png  test MSE and SSIM per field for the handoff, v2 winners and baselines
    fig_ema_vs_raw.pdf/.png      validation MSE per epoch, averaged against raw weights (v2 runs)
    fig_heatmap_L2_test.pdf/.png truth against prediction intensity heatmaps for L2 on the test fields
    paper_figures_data.csv       the numbers behind fig_tradeoff and fig_per_field_test
    heatmap_L2_test_counts.csv   the bin counts behind fig_heatmap_L2_test

The heatmap uses test predictions that the final look already produced for L2. It is a
visualization of those scores, not a new evaluation, and nothing was selected from it.
"""

import csv
import json
import statistics as stats
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "somesh" / "runs"
EVIDENCE = ROOT / "somesh" / "evidence"
OUT = ROOT / "somesh" / "figures"

COLORS = {"A": "#7f7f7f", "v1": "#000000", "S1": "#0072B2", "S2": "#009E73", "L1": "#E69F00", "L2": "#c0392b",
          "baseline": "#bbbbbb", "isl": "#CC79A7"}
LABELS = {"A": "v1 run A", "v1": "v1 handoff", "S1": "S1", "S2": "S2", "L1": "L1", "L2": "L2",
          "baseline": "flat image", "isl": "Google ISL"}
RUN_DIRS = {"A": "final_seed438", "v1": "candidateB_lr3e-4_seed438", "S1": "v2_S1", "S2": "v2_S2",
            "L1": "v2_L1", "L2": "v2_L2"}

try:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    probe = plt.figure()
    probe.text(0.5, 0.5, r"$x$")
    probe.canvas.draw()
    plt.close(probe)
except Exception:
    plt.rcParams.update({"text.usetex": False, "font.family": "serif"})
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 1.0, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def run_log(key):
    rows = [json.loads(line) for line in (RUNS / RUN_DIRS[key] / "log.jsonl").read_text().splitlines() if line.strip()]
    return rows


def parameter_count(run_dir):
    from vspipe.model import UNet, count_parameters

    best = json.loads((RUNS / run_dir / "best.json").read_text())
    return count_parameters(UNet(**best["config"]))


LABEL_OFFSETS = {  # points of text offset, set by hand where two models sit close together
    ("left", "A"): (6, -2), ("left", "v1"): (6, -2), ("left", "S1"): (6, -9), ("left", "S2"): (6, 4),
    ("right", "A"): (6, -9), ("right", "v1"): (6, 5), ("right", "S1"): (6, -9), ("right", "S2"): (6, 4),
}


def tradeoff_figure(data_rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for row in data_rows:
        color = COLORS[row["key"]]
        marker = "o" if row["picked"] else "s"
        for ax, name, value in ((left, "left", row["validation_mse"]),
                                (right, "right", row["seconds_per_1000_crops"])):
            ax.scatter(row["parameters"], value, color=color, marker=marker, s=28, zorder=3)
            ax.annotate(LABELS[row["key"]], (row["parameters"], value), textcoords="offset points",
                        xytext=LABEL_OFFSETS.get((name, row["key"]), (5, 3)), fontsize=6.5)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("Parameters")
        clean_axes(ax)
    left.set_yscale("log")
    left.set_ylabel("Validation MSE (best epoch)")
    right.set_ylabel("Seconds per 1,000 training crops")
    left.text(-0.2, 1.02, "A", transform=left.transAxes, fontsize=10, va="bottom")
    right.text(-0.2, 1.02, "B", transform=right.transAxes, fontsize=10, va="bottom")
    fig.text(0.5, 0.012, "Circles: chosen for the handoff or a v2 track. Squares: other candidates.\n"
             "Time: median epoch time per 1,000 training crops, including validation.\n"
             "The v1 runs used batch 4 and the v2 runs batch 8.", ha="center", fontsize=6.3)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.5)
    save(fig, "fig_tradeoff")


def per_field_figure(table):
    fields = ["test0", "test1", "test2"]
    order = ["baseline", "v1", "S1", "L2", "isl"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    width = 0.16
    for ax, (metric, title) in zip(axes, [("mse_green", "MSE, green"), ("mse_blue", "MSE, blue"),
                                          ("ssim", "SSIM, mean of channels")]):
        for i, key in enumerate(order):
            values = [table[(key, f)][metric] for f in fields]
            ax.bar(np.arange(3) + (i - 2) * width, values, width, color=COLORS[key], label=LABELS[key])
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"test{i}\n{table[('L2', f)]['well']}" for i, f in enumerate(fields)], fontsize=6.5)
        ax.set_title(title, fontsize=8)
        clean_axes(ax)
    axes[0].set_ylabel("Mean squared error")
    axes[2].set_ylabel("Structural similarity")
    axes[2].set_ylim(0.5, 0.95)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    for ax, letter in zip(axes, "ABC"):
        ax.text(-0.18, 1.04, letter, transform=ax.transAxes, fontsize=10, va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0)
    save(fig, "fig_per_field_test")


def ema_figure():
    picks = {"S1": "same size, MSE", "S2": "same size, L1", "L1": "width 32, depth 3", "L2": "width 64, depth 3"}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True)
    for ax, (key, label) in zip(axes.flat, picks.items()):
        rows = run_log(key)
        best = json.loads((RUNS / RUN_DIRS[key] / "best.json").read_text())
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["validation_mse_mean"] for r in rows], color=COLORS[key], lw=1.2, label="averaged weights")
        ax.plot(epochs, [r["raw_validation_mse_mean"] for r in rows], color=COLORS[key], lw=0.8, ls=":", label="raw weights")
        ax.plot(best["epoch"], best["validation_mse_mean"], "o", color=COLORS[key], mfc="none", ms=7, mew=1.3)
        ax.set_yscale("log")
        ax.set_title(f"{LABELS[key]}: {label}", fontsize=8)
        clean_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation MSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.2, w_pad=1.2)
    save(fig, "fig_ema_vs_raw")


def heatmap_figure():
    import csv as csv_module

    from vspipe.correlation import PAPER_SAMPLE, pearson

    seed = 438  # the training seed, which the Pearson reports also used
    from vspipe.data import find_fields, load_fluorescence, normalize

    fields = find_fields(ROOT.parent / "vs_dataset")
    frozen = RUNS / RUN_DIRS["L2"] / "frozen_eval"
    truths, preds = {"green": [], "blue": []}, {"green": [], "blue": []}
    for field_id in ("test0", "test1", "test2"):
        truth = normalize(load_fluorescence(fields[field_id]))
        prediction = np.load(frozen / f"pred_{field_id}.npy")
        n_pixels = truth.shape[1] * truth.shape[2]
        rng = np.random.default_rng(seed)
        picked = np.sort(rng.choice(n_pixels, size=min(PAPER_SAMPLE, n_pixels), replace=False))
        for c, name in enumerate(("green", "blue")):
            truths[name].append(truth[c].reshape(-1)[picked])
            preds[name].append(prediction[c].reshape(-1)[picked])

    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0))
    count_rows = []
    for ax, name in zip(axes, ("green", "blue")):
        t = np.concatenate(truths[name]).astype(np.float64)
        p = np.clip(np.concatenate(preds[name]).astype(np.float64), 0, 1)
        counts, _, _ = np.histogram2d(t, p, bins=[edges, edges])  # rows: truth, columns: prediction
        per_thousand = counts / len(t) * 1000
        image = ax.imshow(per_thousand.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma_r", vmin=0,
                          vmax=max(per_thousand.max(), 1))
        for i in range(10):
            for j in range(10):
                value = per_thousand[i, j]
                if value >= 1:
                    ax.text(edges[i] + 0.05, edges[j] + 0.05, f"{value:.0f}", ha="center", va="center", fontsize=5,
                            color="black" if value < per_thousand.max() / 2 else "white")
        r = pearson(t, p)
        ax.text(0.04, 0.94, rf"$\rho = {r:.2f}$", transform=ax.transAxes, fontsize=8, va="top", color="black",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.set_xlabel("True intensity")
        ax.set_ylabel("Predicted intensity")
        ax.set_title(name.capitalize(), fontsize=8)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        fig.colorbar(image, ax=ax, fraction=0.046, label="per 1,000 pixels")
        for i in range(10):
            for j in range(10):
                count_rows.append({"channel": name, "true_bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}",
                                   "predicted_bin": f"{edges[j]:.1f}-{edges[j + 1]:.1f}",
                                   "per_thousand": round(float(per_thousand[i, j]), 3)})
    fig.text(0.5, 0.01, "Test fields r03c04, r03c06, r03c07. 1,000,000 random pixels per channel (seed 438), "
             "bin width 0.1.\nCounts are per 1,000 sampled pixels. Predictions from the final look.",
             ha="center", fontsize=6.3)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.5)
    save(fig, "fig_heatmap_L2_test")
    with open(OUT / "heatmap_L2_test_counts.csv", "w", newline="") as handle:
        writer = csv_module.DictWriter(handle, fieldnames=list(count_rows[0]))
        writer.writeheader()
        writer.writerows(count_rows)


def collect_per_field():
    table = {}
    for key in ("v1", "S1", "L2"):
        summary = json.loads((RUNS / RUN_DIRS[key] / "frozen_eval" / "summary.json").read_text())
        source = next(k for k in summary["sources"] if k.startswith("checkpoint:"))
        for row in summary["sources"][source]["per_field"]:
            table[(key, row["field"])] = {**row, "ssim": (row["ssim_green"] + row["ssim_blue"]) / 2, "well": row["well"]}
    summary = json.loads((RUNS / RUN_DIRS["v1"] / "frozen_eval" / "summary.json").read_text())
    for row in summary["sources"]["train_mean_baseline"]["per_field"]:
        table[("baseline", row["field"])] = {**row, "ssim": (row["ssim_green"] + row["ssim_blue"]) / 2, "well": row["well"]}
    for row in summary["sources"]["reference_isl"]["per_field"]:
        table[("isl", row["field"])] = {**row, "ssim": (row["ssim_green"] + row["ssim_blue"]) / 2, "well": row["well"]}
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    tradeoff_rows = []
    for key in ("A", "v1", "S1", "S2", "L1", "L2"):
        best = json.loads((RUNS / RUN_DIRS[key] / "best.json").read_text())
        rows = run_log(key)
        samples = [rows[0]["samples_seen"]] + [b["samples_seen"] - a["samples_seen"]
                                                for a, b in zip(rows, rows[1:])]
        per_thousand = [1000 * r["epoch_seconds"] / n for r, n in zip(rows[1:], samples[1:])] or \
                       [1000 * rows[0]["epoch_seconds"] / samples[0]]
        tradeoff_rows.append({
            "key": key, "label": LABELS[key], "parameters": parameter_count(RUN_DIRS[key]),
            "validation_mse": best["validation_mse_mean"], "chosen_epoch": best["epoch"],
            "batch_size": rows[0]["batch_size"], "crops_per_epoch": samples[1] if len(samples) > 1 else samples[0],
            "seconds_per_1000_crops": round(stats.median(per_thousand), 2),
            "picked": key in ("v1", "S1", "L2"),
        })
    tradeoff_figure(tradeoff_rows)
    with open(OUT / "paper_figures_data.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tradeoff_rows[0]))
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    table = collect_per_field()
    per_field_figure(table)
    with open(OUT / "paper_figures_data.csv", "a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([])
        writer.writerow(["per_field_test", "model", "field", "well", "mse_green", "mse_blue", "ssim_mean"])
        for (key, field), row in sorted(table.items()):
            writer.writerow(["", key, field, row["well"], row["mse_green"], row["mse_blue"], row["ssim"]])

    ema_figure()
    heatmap_figure()

    print("tradeoff:")
    for row in tradeoff_rows:
        print(f"  {row['label']:14s} params {row['parameters']:>10,}  val MSE {row['validation_mse']:.6f}  "
              f"s/1000 crops {row['seconds_per_1000_crops']}")
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
