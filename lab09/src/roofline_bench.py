import time
import numpy as np
import torch


def run_roofline_experiment(
    gemm_sizes=(128, 256, 512, 1024, 2048),
    add_elements: int = 16_777_216,  # 16M float32 elements (~64 MB per array)
    published_peak_gflops: float = None,
    published_peak_bw_gbps: float = None,
    warmup: int = 10,
    repetitions: int = 50,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
):
    """
    Task 5:
      - Times matrix multiplications of sizes [128, 256, 512, 1024, 2048].
        Achieved FLOP/s = 2 * n^3 / time.
      - Times an element-wise add.
        Achieved memory bandwidth = 3 * 4 * N / time (bytes/s), converted to GB/s.
      - Compares against published CPU peak values and classifies workloads as
        compute-bound or memory-bound.
    """
    torch.manual_seed(seed)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    gemm_results = []
    print("\n=== Task 5: Roofline-Style Compute & Bandwidth Experiment ===")
    for n in gemm_sizes:
        a = torch.randn(n, n, dtype=torch.float32, device=device)
        b = torch.randn(n, n, dtype=torch.float32, device=device)

        for _ in range(warmup):
            _ = a @ b
        _sync()

        times = []
        for _ in range(repetitions):
            _sync()
            t0 = time.perf_counter()
            _ = a @ b
            _sync()
            times.append(time.perf_counter() - t0)

        dt = float(np.median(times))
        flops = 2.0 * (n ** 3)
        achieved_flops = flops / dt if dt > 0 else 0.0
        achieved_gflops = achieved_flops / 1e9

        # Arithmetic intensity for square GEMM (n x n) reading A, B and writing C:
        # 2*n^3 FLOPs over 3*4*n^2 bytes -> n / 6 FLOPs/byte
        arith_intensity = n / 6.0

        gemm_results.append({
            "n": n,
            "median_time_ms": dt * 1000.0,
            "achieved_gflops": achieved_gflops,
            "arithmetic_intensity_flops_per_byte": arith_intensity,
        })
        print(
            f"  GEMM {n:>4}x{n:<4} | median={dt * 1000.0:>7.3f} ms | "
            f"achieved={achieved_gflops:>7.2f} GFLOP/s | AI={arith_intensity:>6.2f} FLOP/B"
        )

    # Element-wise vector add: c = a + b (read a, read b, write c -> 3 * 4 * N bytes)
    va = torch.randn(add_elements, dtype=torch.float32, device=device)
    vb = torch.randn(add_elements, dtype=torch.float32, device=device)

    for _ in range(warmup):
        _ = va + vb
    _sync()

    add_times = []
    for _ in range(repetitions):
        _sync()
        t0 = time.perf_counter()
        _ = va + vb
        _sync()
        add_times.append(time.perf_counter() - t0)

    dt_add = float(np.median(add_times))
    bytes_moved = 3.0 * 4.0 * add_elements
    achieved_bw_bps = bytes_moved / dt_add if dt_add > 0 else 0.0
    achieved_bw_gbps = achieved_bw_bps / 1e9
    # Element-wise add does 1 FLOP per element across 12 bytes -> ~0.083 FLOPs/byte
    add_ai = 1.0 / 12.0

    print(
        f"  VecAdd N={add_elements} | median={dt_add * 1000.0:>7.3f} ms | "
        f"achieved BW={achieved_bw_gbps:>6.2f} GB/s | AI={add_ai:.4f} FLOP/B"
    )

    # Classification against published CPU peak (if supplied)
    peak_gflops_val = None
    for r in gemm_results:
        r["classification"] = "memory-bound (low AI / small tile)"

    if published_peak_gflops and published_peak_gflops > 0:
        for r in gemm_results:
            frac = r["achieved_gflops"] / published_peak_gflops
            if frac >= 0.35 or r["n"] >= 1024:
                r["classification"] = f"approaching/compute-bound ({frac * 100:.1f}% of {published_peak_gflops:.1f} GFLOP/s peak)"
            else:
                r["classification"] = f"memory/cache/overhead-bound ({frac * 100:.1f}% of {published_peak_gflops:.1f} GFLOP/s peak)"

    add_classification = "memory-bound (low arithmetic intensity ~0.083 FLOP/byte)"
    if published_peak_bw_gbps and published_peak_bw_gbps > 0:
        bw_frac = achieved_bw_gbps / published_peak_bw_gbps
        add_classification = f"memory-bound ({bw_frac * 100:.1f}% of {published_peak_bw_gbps:.1f} GB/s peak BW)"

    print(f"  Element-wise add classification: {add_classification}")

    return {
        "gemm": gemm_results,
        "vector_add": {
            "elements": add_elements,
            "median_time_ms": dt_add * 1000.0,
            "achieved_bw_gbps": achieved_bw_gbps,
            "arithmetic_intensity_flops_per_byte": add_ai,
            "classification": add_classification,
        },
        "published_peak_gflops": published_peak_gflops,
        "published_peak_bw_gbps": published_peak_bw_gbps,
    }