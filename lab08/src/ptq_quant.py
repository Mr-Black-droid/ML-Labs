import os
import copy
import time
import platform
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx


def select_quant_backend() -> str:
    """
    Selects 'qnnpack' for Apple Silicon / ARM CPUs,
    and 'fbgemm' for Intel/AMD x86_64 CPUs.
    """
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if (sys_name == "darwin" and ("arm" in machine or "aarch64" in machine)) or (
        "arm" in machine or "aarch64" in machine
    ):
        backend = "qnnpack"
    else:
        backend = "fbgemm"
    torch.backends.quantized.engine = backend
    return backend


def measure_model_size_mb(model: nn.Module, path: str = "tmp_quant.pt") -> float:
    torch.save(model.state_dict(), path)
    size_mb = os.path.getsize(path) / (1024 ** 2)
    if os.path.exists(path):
        os.remove(path)
    return size_mb


@torch.no_grad()
def evaluate_model(model: nn.Module, loader, device: torch.device = torch.device("cpu")) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


@torch.no_grad()
def benchmark_latency_ms(model: nn.Module, input_shape=(1, 1, 28, 28), runs: int = 400, warmup: int = 40) -> float:
    model.eval()
    x = torch.randn(*input_shape, device="cpu")
    for _ in range(warmup):
        _ = model(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    return (time.perf_counter() - t0) * 1000.0 / runs


def apply_dynamic_quantization(float_model: nn.Module, test_loader, backend: str = None):
    """
    Task 2: Post-training dynamic quantization.
    """
    if backend is None:
        backend = select_quant_backend()
    else:
        torch.backends.quantized.engine = backend

    model_cpu = copy.deepcopy(float_model).to("cpu").eval()
    q_dyn = torch.ao.quantization.quantize_dynamic(
        model_cpu,
        qconfig_spec={nn.Linear},
        dtype=torch.qint8,
    )
    acc = evaluate_model(q_dyn, test_loader, device=torch.device("cpu"))
    size_mb = measure_model_size_mb(q_dyn, "dyn_quant.pt")
    lat_ms = benchmark_latency_ms(q_dyn)

    print(f"\n=== Task 2: Post-Training Dynamic Quantization (backend={backend}) ===")
    print(f"  Accuracy : {acc:.2f}% | Size: {size_mb:.3f} MB | CPU Latency: {lat_ms:.3f} ms")
    return q_dyn, {"backend": backend, "acc": acc, "size_mb": size_mb, "latency_ms": lat_ms}


def apply_static_quantization(float_model: nn.Module, calib_loader, test_loader,
                              num_calib_images: int = 500, backend: str = None):
    """
    Task 3: Post-training static quantization calibrated on `num_calib_images` (500)
    from real training data using FX graph mode.
    """
    if backend is None:
        backend = select_quant_backend()
    else:
        torch.backends.quantized.engine = backend

    model_cpu = copy.deepcopy(float_model).to("cpu").eval()
    qconfig = get_default_qconfig(backend)
    qconfig_dict = {"": qconfig}

    calib_samples = []
    seen = 0
    for x, _ in calib_loader:
        for img in x:
            calib_samples.append(img.unsqueeze(0))
            seen += 1
            if seen >= num_calib_images:
                break
        if seen >= num_calib_images:
            break
    calib_batch = torch.cat(calib_samples, dim=0)
    example_inputs = (calib_batch[:1],)

    prepared = prepare_fx(model_cpu, qconfig_dict, example_inputs=example_inputs)
    with torch.no_grad():
        prepared(calib_batch)
    q_static = convert_fx(prepared)

    acc = evaluate_model(q_static, test_loader, device=torch.device("cpu"))
    size_mb = measure_model_size_mb(q_static, "static_quant.pt")
    lat_ms = benchmark_latency_ms(q_static)

    print(f"\n=== Task 3: Post-Training Static Quantization (backend={backend}, n_calib={seen}) ===")
    print(f"  Accuracy : {acc:.2f}% | Size: {size_mb:.3f} MB | CPU Latency: {lat_ms:.3f} ms")
    return q_static, {"backend": backend, "calib_images": seen, "acc": acc, "size_mb": size_mb, "latency_ms": lat_ms}