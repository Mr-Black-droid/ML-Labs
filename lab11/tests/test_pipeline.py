import numpy as np
import torch

from src.compress import export_onnx, prune
from src.data import load_config
from src.detect import open_session
from src.features import log_mel, to_windows
from src.model import build_model, count_parameters

CFG = load_config("configs/pump.yaml")


def test_feature_shapes():
    audio = np.zeros(160000, dtype=np.float32)          # 10 s at 16 kHz
    spec = log_mel(audio, CFG["features"])
    assert spec.shape == (311, 128)
    assert to_windows(spec, 5).shape == (307, 640)


def test_windows_keep_time_order():
    spec = np.arange(12, dtype=np.float32).reshape(6, 2)
    np.testing.assert_array_equal(to_windows(spec, 3)[1], spec[1:4].ravel())


def test_pruning_reduces_parameters_and_runs():
    model = build_model(CFG).eval()
    small = prune(CFG, model, 0.3)
    assert count_parameters(small) < count_parameters(model)
    assert small.widths[4] == 8                         # bottleneck untouched
    assert small(torch.randn(3, 640)).shape == (3,)


def test_onnx_matches_pytorch_and_fits_size_limit(tmp_path):
    model = build_model(CFG).eval()
    path = tmp_path / "m.onnx"
    export_onnx(model, path)
    x = np.random.default_rng(0).normal(size=(4, 640)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = open_session(path).run(None, {"windows": x})[0]
    np.testing.assert_allclose(got, expected, rtol=1e-4)
    assert path.stat().st_size / 1e6 <= CFG["constraints"]["max_size_mb"]
