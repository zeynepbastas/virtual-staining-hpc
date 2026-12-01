"""John: strong scaling of the process pool, and process pool versus Slurm job array.

Run from the repo root once the jobs have finished (on Markov inside the container, or on a
laptop after `git pull`; it needs pandas and matplotlib, not torch):

    python john/analyze_scaling.py
    python john/analyze_scaling.py --member john --include-local   # local test rows too

Reads
    results/raw/<member>/*.csv        rows written by vspipe.run, experiments
                                      cpu_workers (slurm/cpu.sbatch) and cpu_array (slurm/array.sbatch)
    results/raw/<member>/sacct_*.txt  from john/save_sacct.sh (optional: queue wait, task start times)

Writes to results/john/
    scaling.csv          per worker count: stage times summed over the fields, speedup and
                         efficiency of the whole pipeline and of the model step alone
    pool_vs_array.csv    the pool at 24 workers next to the 6-task x 4-core array (same 24 cores)
    sacct_summary.csv    per Slurm job or array task: queue wait, run time, node, cores
    numbers.txt          every number the write-up needs, in one place
    figures/strong_scaling.{png,pdf}, figures/pool_vs_array.{png,pdf}

Definitions (state these in section 2.6)
    T(p)          sum over the six fields of the median (over 5 trials) wall time with p workers,
                  from reading the 13 PNGs to writing the prediction (t_total)
    speedup       S(p) = T(1) / T(p);   efficiency E(p) = S(p) / p
    model step    the same with t_process (the parallel map, including sending tiles to the
                  workers and results back) instead of t_total
    serial stages read + tile + reassemble + write: the parent process does these alone
    Amdahl fit    T(p) / T(1) = s + (1 - s) / p, least squares over all p; 1 / s is the ceiling
    array         compute time = slowest task's median t_total (the tasks run at the same time);
                  check in sacct_summary.csv that they really did start together
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vspipe.analyze import STAGE_COLORS, STAGES, filter_results, load_results, per_field_medians  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POOL_EXPERIMENT = "cpu_workers"
ARRAY_EXPERIMENT = "cpu_array"
SERIAL_STAGES = ["t_read", "t_tile", "t_reassemble", "t_write"]
STAGE_TIMES = ["t_read", "t_tile", "t_process", "t_reassemble", "t_write"]

# Same categorical order as vspipe.analyze, so the figures read as one set.
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8a8a"
TEXT = "#333333"
FONT = 13  # readable on a slide and in the paper


# --------------------------------------------------------------------------- strong scaling

def scaling_table(medians: pd.DataFrame) -> pd.DataFrame:
    """One row per worker count: field-summed stage times, speedup, efficiency, Amdahl fit."""
    pool = medians[medians["experiment"] == POOL_EXPERIMENT]
    if pool.empty:
        raise ValueError(f"no {POOL_EXPERIMENT} rows; run MEMBER=<you> sbatch slurm/cpu.sbatch first")
    other_settings = pool[["threads", "batch_size", "tile_size", "overlap", "weights"]].drop_duplicates()
    if len(other_settings) > 1:
        raise ValueError(f"{POOL_EXPERIMENT} rows mix settings; expected one config per worker count:\n"
                         f"{other_settings.to_string(index=False)}")

    grouped = pool.groupby("workers")
    table = grouped[STAGE_TIMES + ["t_total", "n_tiles"]].sum()
    table["n_fields"] = grouped.size()
    table["min_trials"] = grouped["n_trials"].min()
    table = table.reset_index().sort_values("workers")

    expected_fields = int(table["n_fields"].max())
    short = table[table["n_fields"] < expected_fields]
    if not short.empty:
        print(f"warning: worker counts {short['workers'].tolist()} have fewer than {expected_fields} fields; "
              "their sums are not comparable")
    if 1 not in set(table["workers"]):
        raise ValueError("no workers = 1 row, so there is no baseline for speedup")

    base = table[table["workers"] == 1].iloc[0]
    table["t_serial"] = table[SERIAL_STAGES].sum(axis=1)
    table["serial_share"] = table["t_serial"] / table["t_total"]
    table["speedup_total"] = base["t_total"] / table["t_total"]
    table["efficiency_total"] = table["speedup_total"] / table["workers"]
    table["speedup_process"] = base["t_process"] / table["t_process"]
    table["efficiency_process"] = table["speedup_process"] / table["workers"]
    table["tiles_per_s_total"] = table["n_tiles"] / table["t_total"]
    table["tiles_per_s_process"] = table["n_tiles"] / table["t_process"]

    s = amdahl_serial_fraction(table["workers"].to_numpy(float), (table["t_total"] / base["t_total"]).to_numpy(float))
    table["amdahl_s"] = s
    table["amdahl_speedup"] = 1.0 / (s + (1.0 - s) / table["workers"])
    return table


def amdahl_serial_fraction(workers: np.ndarray, relative_time: np.ndarray) -> float:
    """Least squares s in  T(p)/T(1) = s + (1 - s)/p,  i.e.  y - 1/p = s (1 - 1/p)."""
    a = 1.0 - 1.0 / workers
    b = relative_time - 1.0 / workers
    if np.sum(a * a) == 0:
        return float("nan")
    return float(np.clip(np.sum(a * b) / np.sum(a * a), 0.0, 1.0))


# --------------------------------------------------------------------------- pool vs array

def pool_vs_array(medians: pd.DataFrame, scaling: pd.DataFrame) -> pd.DataFrame | None:
    """The array's slowest task next to the pool with the same total number of cores."""
    array = medians[medians["experiment"] == ARRAY_EXPERIMENT]
    if array.empty:
        return None
    workers_per_task = sorted(array["workers"].unique())
    if len(workers_per_task) != 1:
        raise ValueError(f"{ARRAY_EXPERIMENT} rows mix worker counts {workers_per_task}")
    w = int(workers_per_task[0])
    n_tasks = array["field"].nunique()
    cores = w * n_tasks

    slowest = array.sort_values("t_total").iloc[-1]
    rows = [{
        "method": f"Slurm array, {n_tasks} tasks x {w} workers",
        "cores": cores,
        "t_compute": slowest["t_total"],
        "slowest_field": slowest["field"],
        "t_sum_over_fields": array["t_total"].sum(),
        "n_tiles": array["n_tiles"].sum(),
        **{c: slowest[c] for c in STAGE_TIMES},
    }]
    pool_row = scaling[scaling["workers"] == cores]
    if pool_row.empty:
        print(f"note: no pool run with {cores} workers to compare the array against")
    else:
        p = pool_row.iloc[0]
        rows.insert(0, {
            "method": f"Process pool, {cores} workers",
            "cores": cores,
            "t_compute": p["t_total"],
            "slowest_field": "",
            "t_sum_over_fields": p["t_total"],
            "n_tiles": p["n_tiles"],
            **{c: p[c] for c in STAGE_TIMES},
        })
    table = pd.DataFrame(rows)
    table["tiles_per_s"] = table["n_tiles"] / table["t_compute"]
    return table


# --------------------------------------------------------------------------- sacct

def load_sacct(raw_dir: Path) -> pd.DataFrame | None:
    files = sorted(raw_dir.glob("sacct_*.txt"))
    if not files:
        return None
    frames = [pd.read_csv(f, sep="|", dtype=str).assign(source_file=f.name) for f in files]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["JobIDRaw"])
    for column in ("Submit", "Start", "End"):
        df[column] = pd.to_datetime(df[column], errors="coerce")
    df["queue_wait_s"] = (df["Start"] - df["Submit"]).dt.total_seconds()
    df["run_s"] = (df["End"] - df["Start"]).dt.total_seconds()
    return df[["JobID", "JobIDRaw", "JobName", "State", "Submit", "Start", "End", "queue_wait_s", "run_s",
               "NodeList", "AllocCPUS", "source_file"]]


def array_schedule(sacct: pd.DataFrame | None) -> dict | None:
    """Queue wait and how far apart the array tasks started (the compute-time comparison
    assumes they ran at the same time)."""
    if sacct is None:
        return None
    tasks = sacct[sacct["JobName"] == "vs-array"]
    if tasks.empty:
        return None
    return {
        "n_tasks": len(tasks),
        "states": ", ".join(sorted(tasks["State"].unique())),
        "nodes": ", ".join(sorted(tasks["NodeList"].unique())),
        "queue_wait_min_s": tasks["queue_wait_s"].min(),
        "queue_wait_max_s": tasks["queue_wait_s"].max(),
        "start_spread_s": (tasks["Start"].max() - tasks["Start"].min()).total_seconds(),
        "turnaround_s": (tasks["End"].max() - tasks["Submit"].min()).total_seconds(),
    }


# --------------------------------------------------------------------------- figures

def style(ax) -> None:
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=FONT - 1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_strong_scaling(table: pd.DataFrame, out_dir: Path) -> Path:
    workers = table["workers"].to_numpy()
    s = table["amdahl_s"].iloc[0]
    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax_s.plot(workers, workers, linestyle="--", color=GRAY, linewidth=1.5, label="ideal (S = p)")
    ax_s.plot(workers, table["speedup_process"], marker="o", markersize=8, linewidth=2, color=ORANGE,
              label="model step only (t_process)")
    ax_s.plot(workers, table["speedup_total"], marker="o", markersize=8, linewidth=2, color=BLUE,
              label="whole pipeline (t_total)")
    ax_s.plot(workers, table["amdahl_speedup"], linestyle=":", linewidth=2, color=BLUE,
              label=f"Amdahl fit, s = {s:.2f}")
    for column, color in (("speedup_process", ORANGE), ("speedup_total", BLUE)):
        value = table[column].iloc[-1]
        ax_s.annotate(f"{value:.1f}x", (workers[-1], value), textcoords="offset points", xytext=(8, 0),
                      va="center", fontsize=FONT, color=TEXT)
    ax_s.set_ylabel("speedup vs 1 worker", fontsize=FONT)
    ax_s.set_ylim(bottom=0)
    ax_s.legend(frameon=False, fontsize=FONT - 2, loc="upper left")

    ax_e.plot(workers, table["efficiency_process"], marker="o", markersize=8, linewidth=2, color=ORANGE,
              label="model step only")
    ax_e.plot(workers, table["efficiency_total"], marker="o", markersize=8, linewidth=2, color=BLUE,
              label="whole pipeline")
    ax_e.set_ylabel("parallel efficiency (S / p)", fontsize=FONT)
    ax_e.set_ylim(0, 1.05)
    ax_e.legend(frameon=False, fontsize=FONT - 2, loc="upper right")

    for ax in (ax_s, ax_e):
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(w) for w in workers])
        ax.set_xlim(workers[0] * 0.85, workers[-1] * 1.6)  # room for the end labels
        ax.set_xlabel("worker processes (1 thread each)", fontsize=FONT)
        style(ax)
    fig.tight_layout()
    return save(fig, out_dir / "strong_scaling")


def plot_pool_vs_array(table: pd.DataFrame, out_dir: Path) -> Path:
    labels = []
    for _, row in table.iterrows():
        if row["method"].startswith("Process pool"):
            labels.append(f"{row['method']}\n(fields one after another)")
        else:
            labels.append(f"{row['method']}\n(fields at the same time; slowest task)")
    fig, ax = plt.subplots(figsize=(11, 1.4 * len(table) + 1.6))
    left = np.zeros(len(table))
    for (column, name), color in zip(STAGES, STAGE_COLORS):
        if column not in table or table[column].sum() <= 0:
            continue  # the cpu has no host-device copies
        values = table[column].to_numpy(float)
        ax.barh(labels, values, left=left, color=color, label=name, height=0.55, edgecolor="white", linewidth=2)
        left += values
    for label, total in zip(labels, table["t_compute"]):
        ax.annotate(f"{total:.1f} s", (total, label), textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=FONT, color=TEXT)
    ax.set_xlim(0, float(table["t_compute"].max()) * 1.15)
    ax.set_xlabel(f"seconds to process the benchmark fields, {int(table['cores'].iloc[0])} cores", fontsize=FONT)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=FONT - 2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    style(ax)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", labelsize=FONT - 1)
    fig.tight_layout()
    return save(fig, out_dir / "pool_vs_array")


def save(fig, stem: Path) -> Path:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return stem.with_suffix(".png")


# --------------------------------------------------------------------------- numbers.txt

def numbers_text(scaling: pd.DataFrame, comparison: pd.DataFrame | None, schedule: dict | None,
                 medians: pd.DataFrame) -> str:
    pool = medians[medians["experiment"] == POOL_EXPERIMENT]
    base = scaling[scaling["workers"] == 1].iloc[0]
    top = scaling.iloc[-1]
    s = scaling["amdahl_s"].iloc[0]
    lines = [
        "STRONG SCALING (process pool, experiment cpu_workers)",
        f"  fields per config {int(scaling['n_fields'].max())} ({', '.join(sorted(pool['field'].unique()))}), "
        f"tiles {int(base['n_tiles'])}, trials per field >= {int(scaling['min_trials'].min())}",
        f"  settings: threads {pool['threads'].iloc[0]}, batch {pool['batch_size'].iloc[0]}, tile "
        f"{pool['tile_size'].iloc[0]}, overlap {pool['overlap'].iloc[0]}, weights {pool['weights'].iloc[0]}",
        f"  1 worker:  total {base['t_total']:.1f} s = read {base['t_read']:.1f} + tile {base['t_tile']:.2f} + "
        f"process {base['t_process']:.1f} + reassemble {base['t_reassemble']:.2f} + write {base['t_write']:.1f}",
        f"  serial stages at 1 worker: {base['t_serial']:.1f} s = {100 * base['serial_share']:.0f}% of the total",
        f"  Amdahl fit: s = {s:.3f}, so the whole-pipeline speedup can not exceed {1 / s:.1f}x" if s > 0
        else "  Amdahl fit: s = 0",
        "",
        "  workers  total(s)  process(s)  serial(s)  speedup  eff   proc.speedup  proc.eff  tiles/s(total)",
    ]
    for _, r in scaling.iterrows():
        lines.append(f"  {int(r['workers']):7d}  {r['t_total']:8.1f}  {r['t_process']:10.2f}  {r['t_serial']:9.1f}  "
                     f"{r['speedup_total']:7.2f}  {r['efficiency_total']:.2f}  {r['speedup_process']:12.2f}  "
                     f"{r['efficiency_process']:8.2f}  {r['tiles_per_s_total']:14.1f}")
    lines += [
        "",
        f"  at {int(top['workers'])} workers the serial stages are {100 * top['serial_share']:.0f}% of the total",
        f"  nodes used: {', '.join(sorted(pool_nodes(medians, POOL_EXPERIMENT)))}",
    ]

    lines += ["", "PROCESS POOL VS SLURM ARRAY"]
    if comparison is None:
        lines.append("  no cpu_array rows yet (MEMBER=<you> sbatch slurm/array.sbatch)")
    else:
        for _, r in comparison.iterrows():
            extra = f", slowest field {r['slowest_field']}" if r["slowest_field"] else ""
            lines.append(f"  {r['method']}: {r['t_compute']:.1f} s on {int(r['cores'])} cores "
                         f"(read {r['t_read']:.1f} s, process {r['t_process']:.1f} s{extra})")
        if len(comparison) == 2:
            ratio = comparison["t_compute"].iloc[0] / comparison["t_compute"].iloc[1]
            lines.append(f"  pool time / array time = {ratio:.2f}")
        lines.append(f"  nodes used by the array: {', '.join(sorted(pool_nodes(medians, ARRAY_EXPERIMENT)))}")
    if schedule is None:
        lines.append("  no sacct record for the array yet (bash john/save_sacct.sh <array job id>)")
    else:
        lines += [
            f"  sacct: {schedule['n_tasks']} tasks, state {schedule['states']}, nodes {schedule['nodes']}",
            f"  queue wait per task {schedule['queue_wait_min_s']:.0f} to {schedule['queue_wait_max_s']:.0f} s; "
            f"tasks started within {schedule['start_spread_s']:.0f} s of each other",
            f"  turnaround, first submit to last task end (warm-up + all trials): {schedule['turnaround_s']:.0f} s",
        ]
        if comparison is not None and schedule["start_spread_s"] > comparison["t_compute"].iloc[-1]:
            lines.append("  WARNING: the tasks did not run at the same time, so the slowest-task compute time "
                         "understates the real wait; say so in the paper or rerun when the queue is quiet")
    return "\n".join(lines) + "\n"


def pool_nodes(medians: pd.DataFrame, experiment: str) -> set[str]:
    return set(medians.loc[medians["experiment"] == experiment, "node"].astype(str))


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="John's strong scaling and pool vs array analysis")
    parser.add_argument("--member", default="john", help="folder under results/raw to read")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "john")
    parser.add_argument("--include-local", action="store_true", help="keep rows without a Slurm job id")
    args = parser.parse_args(argv)

    raw_dir = args.results / args.member
    df = filter_results(load_results(raw_dir), [POOL_EXPERIMENT, ARRAY_EXPERIMENT], args.include_local)
    medians = per_field_medians(df)
    # per_field_medians drops the node column; keep one node per config and field for the record
    nodes = df.groupby(["experiment", "workers", "field"])["node"].agg(lambda s: ",".join(sorted(set(map(str, s)))))
    medians = medians.merge(nodes.reset_index(), on=["experiment", "workers", "field"], how="left")

    scaling = scaling_table(medians)
    comparison = pool_vs_array(medians, scaling)
    sacct = load_sacct(raw_dir)
    schedule = array_schedule(sacct)

    args.out.mkdir(parents=True, exist_ok=True)
    scaling.to_csv(args.out / "scaling.csv", index=False)
    if comparison is not None:
        comparison.to_csv(args.out / "pool_vs_array.csv", index=False)
    if sacct is not None:
        sacct.to_csv(args.out / "sacct_summary.csv", index=False)
    text = numbers_text(scaling, comparison, schedule, medians)
    (args.out / "numbers.txt").write_text(text)
    print(text)

    figures = args.out / "figures"
    print(f"figure: {plot_strong_scaling(scaling, figures)}")
    if comparison is not None:
        print(f"figure: {plot_pool_vs_array(comparison, figures)}")
    print(f"tables: {args.out}")


if __name__ == "__main__":
    main()
