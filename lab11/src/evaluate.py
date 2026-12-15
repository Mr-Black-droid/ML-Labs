"""AUC, pAUC, F1 and false-positive rate per machine ID for every ONNX model.

    python -m src.evaluate --config configs/pump.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from .data import index_folder, load_config, split_train_val
from .detect import clip_score, open_session

MODELS = ("baseline_fp32", "pruned_fp32", "pruned_int8")


def evaluate(cfg, model_path):
    session = open_session(model_path)
    _, val_files = split_train_val(cfg)
    q = cfg["detection"]["threshold_percentile"]
    thresholds = {mid: float(np.percentile([clip_score(session, f, cfg) for f in files], q))
                  for mid, files in val_files.items()}

    test = index_folder(Path(cfg["paths"]["data_dir"]) / "test")
    per_id = {}
    for mid in sorted({m for _, m, _ in test}):
        rows = [(f, y) for f, m, y in test if m == mid]
        y = np.array([label for _, label in rows])
        s = np.array([clip_score(session, f, cfg) for f, _ in rows])
        pred = (s > thresholds[mid]).astype(int)
        per_id[mid] = {
            "auc": float(roc_auc_score(y, s)),
            "pauc": float(roc_auc_score(y, s, max_fpr=0.1)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "fpr": float(pred[y == 0].mean()),
            "recall": float(pred[y == 1].mean()),
        }
    mean = {k: float(np.mean([v[k] for v in per_id.values()])) for k in next(iter(per_id.values()))}
    return {"thresholds": thresholds, "per_id": per_id, "mean": mean}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pump.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["paths"]["artifacts_dir"])

    results = {}
    for name in MODELS:
        results[name] = evaluate(cfg, out / f"{name}.onnx")
        print(f"\n{name}\n  id    AUC    pAUC   F1     FPR    recall")
        rows = {**results[name]["per_id"], "mean": results[name]["mean"]}
        for mid, r in rows.items():
            print(f"  {mid:4s}  " + "  ".join(f"{v:.3f}" for v in r.values()))
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
