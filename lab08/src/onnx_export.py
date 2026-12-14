import os
import time
import numpy as np
import torch
import torch.nn as nn

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


def export_and_verify_onnx(model: nn.Module, onnx_path: str = "model_fp32.onnx",
                           tol: float = 1e-4, runs: int = 400, warmup: int = 40):
    """
    Exports PyTorch model to ONNX, checks numerical agreement within `tol` (1e-4),
    and measures inference latency in ONNX Runtime.
    """
    cpu_model = model.to("cpu").eval()
    dummy_input = torch.randn(1, 1, 28, 28, dtype=torch.float32)

    with torch.no_grad():
        pt_out = cpu_model(dummy_input).numpy()

    torch.onnx.export(
        cpu_model,
        (dummy_input,),
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    onnx_size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
    print(f"\n=== Task 4: ONNX Export & ONNX Runtime Verification ===")
    print(f"  Exported ONNX file: {onnx_path} ({onnx_size_mb:.3f} MB)")

    if not HAS_ORT:
        print("  [Warning] onnxruntime not installed; skipping ORT session execution.")
        return {"onnx_path": onnx_path, "onnx_size_mb": onnx_size_mb, "max_abs_diff": None, "ort_latency_ms": None}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x_np = dummy_input.numpy()

    ort_out = sess.run(None, {inp_name: x_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    within_tol = max_abs_diff < tol

    print(f"  Max abs diff vs PyTorch: {max_abs_diff:.2e} (threshold < {tol:.0e}) -> {'PASS' if within_tol else 'FAIL'}")
    assert within_tol, f"ONNX output mismatch exceeded tolerance: {max_abs_diff} >= {tol}"

    for _ in range(warmup):
        _ = sess.run(None, {inp_name: x_np})

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = sess.run(None, {inp_name: x_np})
    ort_latency_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"  ONNX Runtime CPU Latency: {ort_latency_ms:.3f} ms / sample")

    return {
        "onnx_path": onnx_path,
        "onnx_size_mb": onnx_size_mb,
        "max_abs_diff": max_abs_diff,
        "ort_latency_ms": ort_latency_ms,
    }