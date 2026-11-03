"""Table of validation and test results for every trained model, typeset with LaTeX.

Usage (from the repo root): python3 somesh/scripts/make_pearson_table.py

Reads the MSE and Pearson reports that already exist for each run:
    somesh/runs/<run>/best.json                   chosen epoch, checkpoint, validation MSE, loss
    somesh/evidence/pcc_validation_<name>/        validation Pearson (train19..21)
    somesh/evidence/pcc_test_<name>/              test Pearson (test0..2), only for runs that were scored
Google's own predictions (reference_isl) are scored here on the test fields.

Writes to somesh/figures/:
    pearson_table.tex, .pdf, .png   the table, typeset with pdflatex
    pearson_table.csv               the same values, one row per model
"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "somesh" / "runs"
EVIDENCE = ROOT / "somesh" / "evidence"
OUT = ROOT / "somesh" / "figures"

MODELS = [  # (key, row label, run directory, selected for handoff or track)
    ("A", "v1 run A", "final_seed438", False),
    ("v1", "v1 run B (handoff)", "candidateB_lr3e-4_seed438", True),
    ("S1", "S1 same size, MSE", "v2_S1", True),
    ("S2", "S2 same size, L1", "v2_S2", False),
    ("L1", "L1 width 32, depth 3", "v2_L1", False),
    ("L2", "L2 width 64, depth 3", "v2_L2", True),
]
PCC_KEYS = ("pcc_green_sampled", "pcc_blue_sampled")


def mean_pcc(path: Path):
    if not path.exists():
        return None
    means = json.loads(path.read_text())["mean_over_fields"]
    return [means[k] for k in PCC_KEYS]


def parameters(config: dict) -> int:
    from vspipe.model import UNet, count_parameters

    return count_parameters(UNet(**config))


def isl_test_pcc() -> list:
    from vspipe.correlation import correlations
    from vspipe.data import find_fields, load_fluorescence, load_reference_prediction, normalize

    fields = find_fields(ROOT.parent / "vs_dataset")
    rows = []
    for field_id in ("test0", "test1", "test2"):
        truth = normalize(load_fluorescence(fields[field_id]))
        rows.append(correlations(normalize(load_reference_prediction(fields[field_id])), truth, seed=438))
    return [float(np.mean([r[k] for r in rows])) for k in PCC_KEYS]


def tex_number(value, digits=3):
    return "--" if value is None else f"{value:.{digits}f}"


def build_rows() -> list[dict]:
    rows = []
    for key, label, run, selected in MODELS:
        run_dir = RUNS / run
        best = json.loads((run_dir / "best.json").read_text())
        manifest = json.loads((run_dir / "run_manifest.json").read_text())["args"]
        val_r = mean_pcc(EVIDENCE / f"pcc_validation_{key}" / "pcc_summary.json")
        test_r = mean_pcc(EVIDENCE / f"pcc_test_{key}" / "pcc_summary.json")
        rows.append({
            "model": label, "selected": selected, "loss": manifest.get("loss", "mse"),
            "parameters": parameters(best["config"]), "epoch": best["epoch"],
            "validation_mse": best["validation_mse_mean"],
            "validation_pcc_green": val_r[0] if val_r else None, "validation_pcc_blue": val_r[1] if val_r else None,
            "test_pcc_green": test_r[0] if test_r else None, "test_pcc_blue": test_r[1] if test_r else None,
        })
    green, blue = isl_test_pcc()
    rows.append({
        "model": "Google ISL (reference, not ours)", "selected": False, "loss": "cross-entropy", "parameters": None,
        "epoch": None, "validation_mse": None, "validation_pcc_green": None, "validation_pcc_blue": None,
        "test_pcc_green": green, "test_pcc_blue": blue,
    })
    return rows


def write_csv(rows: list[dict]) -> None:
    with open(OUT / "pearson_table.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_tex(rows: list[dict]) -> str:
    body = []
    for r in rows:
        name = r["model"] + (r"\textsuperscript{\dag}" if r["selected"] else "")
        params = "--" if r["parameters"] is None else f"{r['parameters']:,}"
        val_mse = "--" if r["validation_mse"] is None else f"{r['validation_mse']:.6f}"
        body.append(" & ".join([
            name, {"mse": "MSE", "l1": "L1"}.get(r["loss"], r["loss"]), params, val_mse,
            tex_number(r["validation_pcc_green"]), tex_number(r["validation_pcc_blue"]),
            tex_number(r["test_pcc_green"]), tex_number(r["test_pcc_blue"]),
        ]) + r" \\")
        if r["model"].startswith("v1 run B"):
            body.append(r"\addlinespace")
    lines = "\n".join(body)
    return rf"""\documentclass[10pt]{{article}}
\usepackage[margin=8mm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage[active,tightpage]{{preview}}
\setlength{{\PreviewBorder}}{{6pt}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{preview}}
\begin{{tabular}}{{l l r r r r r r r}}
\toprule
 & & & & \multicolumn{{2}}{{c}}{{Validation}} & \multicolumn{{2}}{{c}}{{Test}} \\
\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
Model & Loss & Parameters & MSE & $r$ green & $r$ blue & $r$ green & $r$ blue \\
\midrule
{lines}
\bottomrule
\end{{tabular}}

\vspace{{2mm}}
\raggedright\small
Pearson $r$ per field, averaged over the three fields, computed on 1,000,000 random pixel locations (seed 438), as in Christiansen et al.\ (2018).
MSE is the mean over validation fields of the mean over channels.
$^{{\dag}}$Chosen by validation MSE for the handoff or for a v2 track.
Test values are blank (--) for runs that were not scored on the test fields.
Google ISL predictions were not made by this project; the test values are its published median predictions.
\end{{preview}}
\end{{document}}
"""


def compile_pdf(tex_text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tex = OUT / "pearson_table.tex"
    tex.write_text(tex_text)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", str(OUT), str(tex)],
                   check=True, stdout=subprocess.DEVNULL)
    for suffix in (".aux", ".log"):
        (OUT / f"pearson_table{suffix}").unlink(missing_ok=True)
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", str(OUT / "pearson_table.pdf"),
                        str(OUT / "pearson_table")], check=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    write_csv(rows)
    compile_pdf(write_tex(rows))
    for r in rows:
        print(f"{r['model']:34s} {r['loss']:14s} {str(r['parameters']):>9s}  val MSE {tex_number(r['validation_mse'], 5):>8s}  "
              f"val r {tex_number(r['validation_pcc_green'])} {tex_number(r['validation_pcc_blue'])}  "
              f"test r {tex_number(r['test_pcc_green'])} {tex_number(r['test_pcc_blue'])}")
    print(f"wrote {OUT / 'pearson_table.pdf'}")


if __name__ == "__main__":
    main()
