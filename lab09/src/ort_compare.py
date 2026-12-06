import time
import numpy as np
import torch
import torch.nn as nn

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


def compare_pytorch_vs_onnxruntime(
    model: nn.Module,
    onnx_path: str = "lab9_model.onnx",
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
):
    """
    Task 7: Compares PyTorch against ONNX Runtime under the exact same protocol
    (seed=42, warmup=10, repetitions=100) and evaluates whether the difference
    exceeds run-to-run variation.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    cpu_model = model.to("cpu").eval()
    x = torch.randn(1, 1, 28, 28, dtype=torch.float32)

    torch.onnx.export(
        cpu_model,
        (x,),
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    def _run_pt_batch():
        with torch.no_grad():
            for _ in range(warmup):
                _ = cpu_model(x)
        vals = []
        with torch.no_grad():
            for _ in range(repetitions):
                t0 = time.perf_counter()
                _ = cpu_model(x)
                vals.append((time.perf_counter() - t0) * 1000.0)
        return np.array(vals, dtype=np.float64)

    # Two independent PyTorch runs to measure within-runtime run-to-run variation
    pt_run1 = _run_pt_batch()
    pt_run2 = _run_pt_batch()
    pt_mean = float(np.mean(np.concatenate([pt_run1, pt_run2])))
    pt_run_to_run_diff_ms = abs(float(np.mean(pt_run1)) - float(np.mean(pt_run2)))
    pt_std_ms = float(np.std(np.concatenate([pt_run1, pt_run2])))

    print("\n=== Task 7: PyTorch vs. ONNX Runtime (Identical Protocol) ===")
    print(
        f"  PyTorch mean : {pt_mean:.4f} ms | run-to-run mean diff: {pt_run_to_run_diff_ms:.4f} ms "
        f"| pooled std: {pt_std_ms:.4f} ms"
    )

    if not HAS_ORT:
        print("  [Info] 'onnxruntime' not installed. Install with: pip install onnxruntime")
        return {"onnxruntime_available": False, "pytorch_mean_ms": pt_mean}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x_np = x.numpy()

    for _ in range(warmup):
        _ = sess.run(None, {inp_name: x_np})

    ort_vals = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x_np})
        ort_vals.append((time.perf_counter() - t0) * 1000.0)

    ort_arr = np.array(ort_vals, dtype=np.float64)
    ort_mean = float(np.mean(ort_arr))
    diff_ms = abs(pt_mean - ort_mean)
    variation_threshold = max(pt_run_to_run_diff_ms, pt_std_ms)
    exceeds_variation = diff_ms > variation_threshold

    print(f"  ONNX RT mean : {ort_mean:.4f} ms | |PT - ORT| diff: {diff_ms:.4f} ms")
    print(
        f"  Exceeds run-to-run variation ({variation_threshold:.4f} ms)? "
        f"{'YES' if exceeds_variation else 'NO'}"
    )

    return {
        "onnxruntime_available": True,
        "pytorch_mean_ms": pt_mean,
        "pytorch_run_to_run_diff_ms": pt_run_to_run_diff_ms,
        "pytorch_pooled_std_ms": pt_std_ms,
        "ort_mean_ms": ort_mean,
        "abs_diff_ms": diff_ms,
        "exceeds_run_to_run_variation": exceeds_variation,
    }