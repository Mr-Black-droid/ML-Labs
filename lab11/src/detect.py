"""Score one recording with the deployed model (no PyTorch needed).

    python -m src.detect ../data/pump/test/anomaly_id_00_00000000.wav
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .data import load_config
from .features import file_windows


def open_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1      # the latency budget is single-threaded CPU
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def clip_score(session, path, cfg):
    windows = file_windows(path, cfg["features"])
    return float(np.mean(session.run(None, {"windows": windows})[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--config", default="configs/pump.yaml")
    parser.add_argument("--model", default="pruned_int8")
    parser.add_argument("--machine-id", help="two digits, e.g. 00 (default: read from file name)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["artifacts_dir"])

    found = re.search(r"id_(\d+)", Path(args.wav).name)
    machine_id = args.machine_id or (found and found.group(1))
    thresholds = json.loads((out / "results.json").read_text())[args.model]["thresholds"]
    if machine_id not in thresholds:
        parser.error(f"--machine-id must be one of {sorted(thresholds)}")

    score = clip_score(open_session(out / f"{args.model}.onnx"), args.wav, cfg)
    verdict = "ANOMALY" if score > thresholds[machine_id] else "normal"
    print(f"score={score:.4f} threshold={thresholds[machine_id]:.4f} -> {verdict}")


if __name__ == "__main__":
    main()
