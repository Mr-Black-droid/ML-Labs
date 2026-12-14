import numpy as np
import pytest
from app.model_loader import FASHION_MEAN, FASHION_STD, preprocess_raw_image


def test_preprocess_28x28_uint8_scale():
    raw = np.full((28, 28), 255.0, dtype=np.float32)
    out = preprocess_raw_image(raw)
    assert out.shape == (1, 1, 28, 28)
    assert out.dtype == np.float32
    expected_val = (1.0 - FASHION_MEAN) / FASHION_STD
    assert np.allclose(out, expected_val, atol=1e-5)


def test_preprocess_28x28_normalized_input():
    raw = np.zeros((28, 28), dtype=np.float32)
    out = preprocess_raw_image(raw)
    assert out.shape == (1, 1, 28, 28)
    expected_val = (0.0 - FASHION_MEAN) / FASHION_STD
    assert np.allclose(out, expected_val, atol=1e-5)


def test_preprocess_invalid_shape_raises():
    with pytest.raises(ValueError):
        preprocess_raw_image(np.zeros((16, 16), dtype=np.float32))