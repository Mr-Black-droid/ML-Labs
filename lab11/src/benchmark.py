"""Check the lab limits: single-thread latency <= 50 ms and model size <= 5 MB.

    python -m src.benchmark --config configs/pump.yaml
Latency is end to end for one 10 s clip: log-mel features + model inference.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from .data import load_config
from .detect import open_session
from .features import log_mel, to_windows

MODELS = ("baseline_fp32", "pruned_fp32", "pruned_int8")


def benchmark(cfg, model_path, runs=1000, warmup=20):
    f = cfg["features"]
    session = open_session(model_path)
    audio = np.random.default_rng(0).normal(0, 0.1, 10 * f["sample_rate"]).astype(np.float32)
    total, infer = [], []
    for i in range(runs + warmup):
        t0 = time.perf_counter()
        windows = to_windows(log_mel(audio, f), f["frames"])
        t1 = time.perf_counter()
        session.run(None, {"windows": windows})[0].mean()
        t2 = time.perf_counter()
        if i >= warmup:
            total.append((t2 - t0) * 1000)
            infer.append((t2 - t1) * 1000)
    return {
        "size_mb": Path(model_path).stat().st_size / 1e6,
        "inference_p50_ms": float(np.percentile(infer, 50)),
        "total_p50_ms": float(np.percentile(total, 50)),
        "total_p95_ms": float(np.percentile(total, 95)),
        "rss_mb": psutil.Process().memory_info().rss / 1e6,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pump.yaml")
    parser.add_argument("--runs", type=int, default=1000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["artifacts_dir"])
    limits = cfg["constraints"]

    report, ok = {"machine": platform.processor() or platform.machine()}, True
    for name in MODELS:
        r = benchmark(cfg, out / f"{name}.onnx", args.runs)
        passed = r["size_mb"] <= limits["max_size_mb"] and r["total_p95_ms"] <= limits["max_latency_ms"]
        ok &= passed or name != "pruned_int8"
        report[name] = r
        print(f"{name:14s} {r['size_mb']:.3f} MB | inference p50 {r['inference_p50_ms']:.2f} ms | "
              f"total p95 {r['total_p95_ms']:.2f} ms | {'PASS' if passed else 'FAIL'}")
    (out / "benchmark.json").write_text(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
