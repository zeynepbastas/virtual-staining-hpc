import pandas as pd
import pytest

from vspipe.analyze import config_label, filter_results, main, per_config_totals, per_field_medians
from vspipe.run import CSV_COLUMNS


def make_rows(**overrides):
    base = {c: 0.0 for c in CSV_COLUMNS}
    base.update(member="z", experiment="gpu_batch", field="test0", device="cuda", workers=1, threads=4,
                batch_size=32, tile_size=256, overlap=16, n_tiles=108, weights="random", trial=1,
                t_read=3.5, t_process=0.1, t_write=0.5, t_total=4.1, tiles_per_s=1000.0, slurm_job_id="1")
    rows = []
    for trial in (1, 2, 3):
        row = dict(base, trial=trial)
        row.update(overrides)
        rows.append(row)
    return rows


def test_filter_drops_local_rows_and_selects_experiments():
    df = pd.DataFrame(make_rows() + make_rows(slurm_job_id=None, experiment="x") + make_rows(experiment="end_to_end"))
    df["source_file"] = "f.csv"
    assert len(filter_results(df, None, include_local=False)) == 6
    assert len(filter_results(df, None, include_local=True)) == 9
    assert set(filter_results(df, ["end_to_end"], False)["experiment"]) == {"end_to_end"}
    with pytest.raises(ValueError):
        filter_results(df, ["nothing"], False)


def test_labels_differ_by_experiment_and_weights():
    df = pd.DataFrame(make_rows() + make_rows(experiment="end_to_end", weights="model.pt", t_write=2.5))
    df["weights"] = df["weights"].astype(str)
    totals = per_config_totals(per_field_medians(df))
    labels = [config_label(r) for _, r in totals.iterrows()]
    assert len(set(labels)) == 2
    assert any("(trained)" in label for label in labels)


def test_main_draws_figures(tmp_path):
    raw = tmp_path / "raw" / "z"
    raw.mkdir(parents=True)
    rows = []
    for batch in (1, 8, 32):
        rows += make_rows(batch_size=batch)
        rows += make_rows(device="cpu", threads=1, batch_size=batch)
        rows += make_rows(device="cpu", threads=4, batch_size=batch)
    pd.DataFrame(rows).to_csv(raw / "1.csv", index=False)
    main(["--results", str(tmp_path / "raw"), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figures" / "batch.png").stat().st_size > 0
    assert (tmp_path / "out" / "figures" / "stages.png").stat().st_size > 0
