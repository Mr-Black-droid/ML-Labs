import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


class FashionMNISTCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def quick_train_cnn(model: nn.Module, train_loader, device: torch.device, epochs: int = 2, lr: float = 1e-3):
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def measure_single_sample_latency(
    model: nn.Module,
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
):
    """
    Task 1 & Task 2:
    Follows protocol (seed=42, warmup=10, repetitions=100) for single-sample inference.
    Captures the very first (cold-start) inference before warm-up, then records steady-state latencies.
    Reports p50, p95, p99, throughput, and plots a latency histogram.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(device).eval()
    x = torch.randn(1, 1, 28, 28, device=device)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Cold-start first inference measurement (before warm-up)
    _sync()
    t_cold_0 = time.perf_counter()
    with torch.no_grad():
        _ = model(x)
    _sync()
    cold_start_ms = (time.perf_counter() - t_cold_0) * 1000.0

    # Warm-up repetitions
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    _sync()

    # Measured repetitions
    latencies_ms = []
    with torch.no_grad():
        for _ in range(repetitions):
            _sync()
            t0 = time.perf_counter()
            _ = model(x)
            _sync()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    throughput_sps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print("\n=== Tasks 1 & 2: Single-Sample Inference Latency ===")
    print(f"  Protocol      : seed={seed}, warmup={warmup}, repetitions={repetitions}, device={device}")
    print(f"  Cold-start (1st): {cold_start_ms:.4f} ms")
    print(f"  p50 (median)  : {p50:.4f} ms")
    print(f"  p95           : {p95:.4f} ms")
    print(f"  p99           : {p99:.4f} ms")
    print(f"  Mean latency  : {mean_ms:.4f} ms | Throughput: {throughput_sps:.1f} samples/s")

    if cold_start_ms > p95:
        print("  Cold-start observation: First inference exceeds p95 due to initial execution/cache/kernel setup.")
    else:
        print("  Cold-start observation: First inference is within p95 under current warm/cached state.")

    # Plot latency histogram
    plt.figure(figsize=(8, 4.8))
    plt.hist(arr, bins=20, color="#2b6cb0", edgecolor="white", alpha=0.88)
    plt.axvline(p50, color="#2f855a", linestyle="--", linewidth=1.8, label=f"p50: {p50:.3f} ms")
    plt.axvline(p95, color="#dd6b20", linestyle="--", linewidth=1.8, label=f"p95: {p95:.3f} ms")
    plt.axvline(p99, color="#c53030", linestyle="--", linewidth=1.8, label=f"p99: {p99:.3f} ms")
    plt.title("Single-Sample Inference Latency Distribution (Fashion-MNIST CNN)")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("latency_histogram.png", dpi=150)
    plt.close()
    print("  Saved histogram to latency_histogram.png")

    return {
        "cold_start_ms": cold_start_ms,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "mean_ms": mean_ms,
        "throughput_sps": throughput_sps,
        "latencies_ms": latencies_ms,
    }