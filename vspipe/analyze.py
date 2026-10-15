"""Combine everyone's CSV files, take medians over trials, and draw the standard figures.

    python -m vspipe.analyze                      # reads results/raw/**/*.csv
    python -m vspipe.analyze --results other/dir  # or somewhere else

Writes:
    results/summary_fields.csv    median of every timing per (config, field)
    results/summary_configs.csv   per config: sum of the field medians, tiles/s, speedup, efficiency
    results/figures/scaling.png   wall time, speedup and efficiency against worker count
    results/figures/stages.png    where the time goes, one stacked bar per config
    results/figures/batch.png     tiles per second against batch size, one line per device

A "config" is everything that identifies a run except the trial and the field. Speedup is
computed against the workers = 1 row of the same config, so John's scaling rows and the
single-worker baseline need the same experiment label, device, batch, threads, tile and
overlap. Each figure is only drawn when the data actually varies along its axis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be chosen before this import)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_COLUMNS = ["member", "experiment", "device", "workers", "threads", "batch_size", "tile_size", "overlap", "weights"]
TIME_COLUMNS = ["t_read", "t_tile", "t_process", "t_h2d", "t_d2h", "t_reassemble", "t_write", "t_total"]
STAGES = [("t_read", "read"), ("t_tile", "tile"), ("t_h2d", "to device"), ("t_process", "process"),
          ("t_d2h", "to host"), ("t_reassemble", "reassemble"), ("t_write", "write")]

# Fixed categorical order, assigned by entity (device) and never cycled.
COLORS = {"cpu": "#2a78d6", "cuda": "#eb6834", "mps": "#1baf7a"}
STAGE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8a8a8a"]


def load_results(root: Path) -> pd.DataFrame:
    files = sorted(root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {root}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["source_file"] = str(path.relative_to(root))
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["weights"] = df["weights"].astype(str)
    return df


def per_field_medians(df: pd.DataFrame) -> pd.DataFrame:
    keys = CONFIG_COLUMNS + ["field"]
    grouped = df.groupby(keys, dropna=False)
    medians = grouped[TIME_COLUMNS + ["tiles_per_s", "n_tiles"]].median()
    medians["n_trials"] = grouped.size()
    return medians.reset_index()


def per_config_totals(medians: pd.DataFrame) -> pd.DataFrame:
    grouped = medians.groupby(CONFIG_COLUMNS, dropna=False)
    totals = grouped[TIME_COLUMNS + ["n_tiles"]].sum()
    totals["n_fields"] = grouped.size()
    totals["tiles_per_s"] = totals["n_tiles"] / totals["t_process"].where(totals["t_process"] > 0)
    totals["io_share"] = (totals["t_read"] + totals["t_write"]) / totals["t_total"]
    totals = totals.reset_index()

    # Speedup and efficiency relative to the single-worker run of the same config.
    others = [c for c in CONFIG_COLUMNS if c != "workers"]
    baseline = totals[totals["workers"] == 1][others + ["t_total"]].rename(columns={"t_total": "t_total_w1"})
    totals = totals.merge(baseline, on=others, how="left")
    totals["speedup"] = totals["t_total_w1"] / totals["t_total"]
    totals["efficiency"] = totals["speedup"] / totals["workers"]
    return totals.drop(columns=["t_total_w1"])


def config_label(row: pd.Series) -> str:
    return f"{row['device']} w={row['workers']} t={row['threads']} b={row['batch_size']} tile={row['tile_size']}"


def plot_scaling(totals: pd.DataFrame, out_dir: Path) -> Path | None:
    scaling = totals[totals["speedup"].notna()]
    if scaling["workers"].nunique() < 2:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    others = [c for c in CONFIG_COLUMNS if c != "workers"]
    for _, group in scaling.groupby(others, dropna=False):
        group = group.sort_values("workers")
        label = f"{group['experiment'].iloc[0]} ({group['device'].iloc[0]}, b={group['batch_size'].iloc[0]})"
        color = COLORS.get(group["device"].iloc[0], "#8a8a8a")
        axes[0].plot(group["workers"], group["t_total"], marker="o", color=color, linewidth=2, label=label)
        axes[1].plot(group["workers"], group["speedup"], marker="o", color=color, linewidth=2, label=label)
        axes[2].plot(group["workers"], group["efficiency"], marker="o", color=color, linewidth=2, label=label)
    workers = sorted(scaling["workers"].unique())
    axes[1].plot(workers, workers, linestyle="--", color="#8a8a8a", linewidth=1, label="ideal")
    for ax, title in zip(axes, ["wall time (s), sum over fields", "speedup vs 1 worker", "parallel efficiency"]):
        ax.set_title(title)
        ax.set_xlabel("worker processes")
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(w) for w in workers])
        ax.grid(True, alpha=0.3)
    axes[0].set_ylim(bottom=0)
    axes[2].set_ylim(0, 1.05)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "scaling.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_stages(totals: pd.DataFrame, out_dir: Path) -> Path | None:
    if totals.empty:
        return None
    rows = totals.sort_values(["device", "workers", "threads", "batch_size", "tile_size"])
    labels = [config_label(r) for _, r in rows.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.8))
    left = pd.Series(0.0, index=rows.index)
    for (column, name), color in zip(STAGES, STAGE_COLORS):
        values = rows[column].fillna(0.0)
        if values.sum() <= 0:
            continue
        ax.barh(labels, values, left=left, color=color, label=name, height=0.6, edgecolor="white", linewidth=1)
        left = left + values.values
    ax.set_xlabel("seconds (median per field, summed over fields)")
    ax.set_title("where the time goes")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "stages.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_batch(totals: pd.DataFrame, out_dir: Path) -> Path | None:
    single = totals[totals["workers"] == 1]
    if single["batch_size"].nunique() < 2:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for (device, threads), group in single.groupby(["device", "threads"]):
        group = group.sort_values("batch_size")
        ax.plot(group["batch_size"], group["tiles_per_s"], marker="o", linewidth=2,
                color=COLORS.get(device, "#8a8a8a"), alpha=1.0 if threads == group["threads"].max() else 0.6,
                label=f"{device}, {threads} thread(s)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size (tiles per forward pass)")
    ax.set_ylabel("tiles per second (model execution only)")
    ax.set_title("throughput against batch size")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "batch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="summarize benchmark CSVs and draw figures")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args(argv)

    df = load_results(args.results)
    medians = per_field_medians(df)
    totals = per_config_totals(medians)
    args.out.mkdir(parents=True, exist_ok=True)
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    medians.to_csv(args.out / "summary_fields.csv", index=False)
    totals.to_csv(args.out / "summary_configs.csv", index=False)
    print(f"{len(df)} rows from {df['source_file'].nunique()} files, {len(totals)} configs")
    show = ["experiment", "device", "workers", "threads", "batch_size", "t_total", "tiles_per_s", "io_share", "speedup", "efficiency"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(totals[show].to_string(index=False))
    for maker in (plot_scaling, plot_stages, plot_batch):
        path = maker(totals, figures)
        print(f"{maker.__name__}: {path if path else 'skipped (nothing varies on that axis yet)'}")


if __name__ == "__main__":
    main()
