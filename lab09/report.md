# Benchmark Protocol — Lab 9 (Fashion-MNIST CNN)

## 1. Benchmark Scope & Workload Definition
* **Workload:** Single-sample inference (`batch_size = 1`, shape `(1, 1, 28, 28)`) on a trained Fashion-MNIST CNN (extended to batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]` in Task 3, thread counts `[1, 2, 4, 8, max]` in Task 4, GEMM/add kernels in Task 5, and ONNX Runtime in Task 7).
* **Primary Metrics:** Latency percentiles (`p50`, `p95`, `p99` in milliseconds) and throughput (samples/sec), plus achieved FLOP/s, memory bandwidth (GB/s), and estimated energy/carbon.
* **Protocol Parameters:** `seed = 42`, `warmup = 10`, `repetitions = 100` (with cold-start/unwarmed initial runs explicitly logged before warm-up/measured repetitions).

## 2. Controlled Environment Conditions
* **Hardware & Power State:** Laptop plugged into AC power (avoiding battery power-saving/throttling governors); background applications closed to minimize OS scheduling jitter and thermal fluctuations.
* **Determinism & Execution Mode:** Fixed random seed (`42`), model set to `.eval()`, inference wrapped in `torch.no_grad()`, and consistent tensor layout/dtype.

## 3. Reddi Chapter 12.4 Benchmark Checklist
* **Workload Representativeness:** Matches the target model architecture and input dimensions rather than synthetic micro-stubs divorced from model execution.
* **Input Data & Preprocessing:** Uses realistic normalized inputs; separates one-time setup/data-loading/compilation from steady-state inference timing.
* **Warm-up & Steady State:** Runs explicit warm-up iterations (`10`) prior to timed repetitions (`100`) so caches, JIT/graph compilation, and thread pools stabilize.
* **Measurement Granularity & Clock:** Uses high-resolution monotonic timing (`time.perf_counter()`), reports tail percentiles (`p50`, `p95`, `p99`) rather than mean alone, and records system/runtime configuration.
* **Statistical Honesty & Reproducibility:** Fixes seeds, compares run-to-run variance against inter-runtime differences, and documents hardware/software environment and estimation caveats.