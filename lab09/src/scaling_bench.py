import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def benchmark_batch_throughput(
    model: nn.Module,
    batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
):
    """
    Task 3: Plots throughput (samples/sec) against batch size [1, 2, 4, 8, 16, 32, 64, 128]
    and identifies the point where throughput scaling plateaus / stops improving substantially.
    """
    torch.manual_seed(seed)
    model = model.to(device).eval()

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    throughputs = []
    latencies_batch_ms = []

    print("\n=== Task 3: Throughput vs. Batch Size ===")
    for bs in batch_sizes:
        x = torch.randn(bs, 1, 28, 28, device=device)
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
        _sync()

        times_s = []
        with torch.no_grad():
            for _ in range(repetitions):
                _sync()
                t0 = time.perf_counter()
                _ = model(x)
                _sync()
                times_s.append(time.perf_counter() - t0)

        mean_batch_s = float(np.mean(times_s))
        tps = bs / mean_batch_s if mean_batch_s > 0 else 0.0
        throughputs.append(tps)
        latencies_batch_ms.append(mean_batch_s * 1000.0)
        print(f"  Batch size {bs:>3}: {tps:>9.1f} samples/s (batch latency: {mean_batch_s * 1000.0:.3f} ms)")

    # Identify point where relative throughput gain drops below 10%
    plateau_bs = batch_sizes[-1]
    for i in range(1, len(batch_sizes)):
        rel_gain = (throughputs[i] - throughputs[i - 1]) / max(throughputs[i - 1], 1e-9)
        if rel_gain < 0.10:
            plateau_bs = batch_sizes[i]
            break

    peak_idx = int(np.argmax(throughputs))
    print(
        f"  Scaling summary: Diminishing returns (<10% gain) around batch size {plateau_bs}; "
        f"peak throughput {throughputs[peak_idx]:.1f} samples/s at batch size {batch_sizes[peak_idx]}."
    )

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(list(batch_sizes), throughputs, marker="o", linewidth=2, color="#1f77b4")
    plt.xscale("log", base=2)
    plt.xticks(list(batch_sizes), [str(b) for b in batch_sizes])
    plt.title("Inference Throughput vs. Batch Size")
    plt.xlabel("Batch Size (log2 scale)")
    plt.ylabel("Throughput (samples / sec)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("throughput_vs_batch_size.png", dpi=150)
    plt.close()
    print("  Saved plot to throughput_vs_batch_size.png")

    return {
        "batch_sizes": list(batch_sizes),
        "throughputs": throughputs,
        "batch_latencies_ms": latencies_batch_ms,
        "diminishing_returns_batch_size": plateau_bs,
        "peak_batch_size": batch_sizes[peak_idx],
    }


def benchmark_thread_speedup(
    model: nn.Module,
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
):
    """
    Task 4: Varies CPU thread count across [1, 2, 4, 8, max] and plots speedup
    against ideal linear speedup.
    """
    torch.manual_seed(seed)
    max_threads = os.cpu_count() or 1
    raw_counts = [1, 2, 4, 8, max_threads]
    thread_counts = sorted(set(t for t in raw_counts if 1 <= t <= max_threads))

    cpu_model = model.to("cpu").eval()
    x = torch.randn(32, 1, 28, 28, device="cpu")
    orig_threads = torch.get_num_threads()

    mean_latencies_ms = []
    print(f"\n=== Task 4: CPU Thread Scaling (detected max logical CPUs = {max_threads}) ===")
    try:
        for t_count in thread_counts:
            torch.set_num_threads(t_count)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = cpu_model(x)

            reps = []
            with torch.no_grad():
                for _ in range(repetitions):
                    t0 = time.perf_counter()
                    _ = cpu_model(x)
                    reps.append((time.perf_counter() - t0) * 1000.0)

            mean_ms = float(np.mean(reps))
            mean_latencies_ms.append(mean_ms)
    finally:
        torch.set_num_threads(orig_threads)

    base_ms = mean_latencies_ms[0]
    speedups = [base_ms / m if m > 0 else 1.0 for m in mean_latencies_ms]
    ideal_speedups = [float(t) for t in thread_counts]

    for t_count, lat_ms, sp in zip(thread_counts, mean_latencies_ms, speedups):
        print(f"  Threads {t_count:>2}: latency={lat_ms:.3f} ms | speedup={sp:.2f}x (ideal={t_count}.00x)")

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(thread_counts, speedups, marker="o", linewidth=2, color="#2b6cb0", label="Measured Speedup")
    plt.plot(thread_counts, ideal_speedups, linestyle="--", linewidth=1.6, color="#718096", label="Ideal Linear Speedup")
    plt.xticks(thread_counts, [str(t) for t in thread_counts])
    plt.title("CPU Thread Speedup vs. Ideal Linear Speedup")
    plt.xlabel("Number of CPU Threads")
    plt.ylabel("Speedup (relative to 1 thread)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("thread_speedup.png", dpi=150)
    plt.close()
    print("  Saved plot to thread_speedup.png")

    return {
        "thread_counts": thread_counts,
        "mean_latencies_ms": mean_latencies_ms,
        "speedups": speedups,
        "ideal_speedups": ideal_speedups,
    }