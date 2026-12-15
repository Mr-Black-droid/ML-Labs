"""Structured pruning -> fine-tune -> ONNX export -> INT8 static quantisation.

    python -m src.compress --config configs/pump.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)

from .data import load_config
from .model import build_model, count_parameters, load_model, save_model
from .train import load_arrays, run_epochs, set_seed


def prune(cfg, model, amount):
    """Remove whole hidden units with the smallest L1 weight norm (bottleneck is kept)."""
    linears = [m for m in model.net.modules() if isinstance(m, torch.nn.Linear)]
    norms = [m for m in model.net.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    bottleneck = len(model.widths) // 2
    keep = [torch.arange(linears[0].in_features)]
    for i, width in enumerate(model.widths):
        if i == bottleneck:
            keep.append(torch.arange(width))
            continue
        # |incoming weights| scaled by the BatchNorm gain = how much the unit can matter
        score = linears[i].weight.abs().sum(1) * norms[i].weight.abs()
        n_keep = max(1, int(round(width * (1 - amount))))
        keep.append(score.topk(n_keep).indices.sort().values)
    keep.append(torch.arange(linears[-1].out_features))

    small = build_model(cfg, [len(k) for k in keep[1:-1]])
    new_linears = [m for m in small.net.modules() if isinstance(m, torch.nn.Linear)]
    new_norms = [m for m in small.net.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    with torch.no_grad():
        small.mean.copy_(model.mean)
        small.std.copy_(model.std)
        for i, (old, new) in enumerate(zip(linears, new_linears)):
            new.weight.copy_(old.weight[keep[i + 1]][:, keep[i]])
            new.bias.copy_(old.bias[keep[i + 1]])
        for i, (old, new) in enumerate(zip(norms, new_norms)):
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(new, name).copy_(getattr(old, name)[keep[i + 1]])
    return small.eval()


def export_onnx(model, path):
    dummy = torch.zeros(1, model.n_mels * model.frames)
    torch.onnx.export(model, dummy, str(path), input_names=["windows"], output_names=["score"],
                      dynamic_axes={"windows": {0: "n"}, "score": {0: "n"}}, opset_version=17)
    onnx.checker.check_model(str(path))


class Calibration(CalibrationDataReader):
    def __init__(self, windows):
        self.batches = iter([{"windows": b} for b in np.array_split(windows, 20) if len(b)])

    def get_next(self):
        return next(self.batches, None)


def quantise(float_path, int8_path, windows):
    # Only the matrix multiplications are quantised; normalisation and the error stay FP32.
    quantize_static(str(float_path), str(int8_path), Calibration(windows),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["MatMul", "Gemm"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pump.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["artifacts_dir"])

    baseline = load_model(cfg, out / "baseline.pt")
    train_x, val_x = load_arrays(cfg)

    p = cfg["pruning"]
    pruned = prune(cfg, baseline, p["amount"])
    print(f"Pruned {count_parameters(baseline):,} -> {count_parameters(pruned):,} parameters")
    pruned, _ = run_epochs(pruned, train_x, val_x, p["finetune_epochs"], p["finetune_lr"],
                           cfg["training"]["batch_size"])
    save_model(pruned, out / "pruned.pt")

    export_onnx(baseline, out / "baseline_fp32.onnx")
    export_onnx(pruned, out / "pruned_fp32.onnx")
    rng = np.random.default_rng(cfg["seed"])
    n = min(cfg["quantization"]["calibration_windows"], len(train_x))
    sample = train_x.numpy()[rng.choice(len(train_x), n, replace=False)]
    quantise(out / "pruned_fp32.onnx", out / "pruned_int8.onnx", sample)

    for name in ("baseline_fp32", "pruned_fp32", "pruned_int8"):
        print(f"{name:14s} {(out / f'{name}.onnx').stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
