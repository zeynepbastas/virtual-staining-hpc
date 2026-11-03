from tests.test_data import make_field
from vspipe.metrics import predict_field, score
from vspipe.model import load_checkpoint
from vspipe.data import find_fields, load_fluorescence, normalize
from vspipe.process import resolve_device
from vspipe.train import main as train_main


def test_train_one_epoch_and_load_checkpoint(tmp_path):
    data = tmp_path / "vs_dataset"
    make_field(data, "test", "r03c04", height=100, width=120)
    for well in ["r02c05", "r02c06", "r02c09"]:
        make_field(data, "train", well, height=100, width=120)

    out = tmp_path / "ckpt" / "model.pt"
    train_main([
        "--data", str(data), "--val-fields", "1", "--epochs", "1", "--crops-per-field", "4",
        "--batch", "4", "--tile", "32", "--overlap", "4", "--base-width", "8", "--out", str(out),
        "--allow-partial-dataset",  # the synthetic fixture is not the 25-field dataset
    ])
    assert out.exists()

    model = load_checkpoint(out)
    field = find_fields(data)["test0"]
    prediction = predict_field(field, model, resolve_device("cpu"), batch=8, tile_size=32, overlap=4)
    result = score(prediction, normalize(load_fluorescence(field)))
    assert prediction.shape == (2, 100, 120)
    assert 0.0 <= result["mse"] <= 1.0 and -1.0 <= result["ssim"] <= 1.0
