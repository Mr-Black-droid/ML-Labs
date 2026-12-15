"""Train the autoencoder on NORMAL pump sounds only (CPU only, no GPU needed).

    python -m src.train --config configs/pump.yaml
"""
import argparse
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch

from .data import load_config, split_train_val, stack_windows
from .model import build_model, count_parameters, save_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epochs(model, train_x, val_x, epochs, lr, batch_size):
    """Fit and keep the weights with the lowest validation loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        start, total, seen = time.time(), 0.0, 0
        model.train()
        for idx in torch.randperm(len(train_x)).split(batch_size):
            if len(idx) < 2:            # BatchNorm needs at least two samples
                continue
            loss = model(train_x[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        model.eval()
        with torch.no_grad():
            val = sum(model(b).sum().item() for b in val_x.split(4096)) / len(val_x)
        history.append((total / seen, val))
        print(f"epoch {epoch:3d}  train {total / seen:.4f}  val {val:.4f}  {time.time() - start:.1f}s")
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), history


def load_arrays(cfg):
    train_files, val_files = split_train_val(cfg)
    val_flat = [f for files in val_files.values() for f in files]
    print(f"Extracting features: {len(train_files)} train clips, {len(val_flat)} validation clips")
    hop = cfg["training"]["train_hop"]
    train_x = torch.from_numpy(stack_windows(train_files, cfg, hop))
    val_x = torch.from_numpy(stack_windows(val_flat, cfg, hop))
    return train_x, val_x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pump.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["artifacts_dir"])
    out.mkdir(parents=True, exist_ok=True)

    train_x, val_x = load_arrays(cfg)
    model = build_model(cfg)
    model.set_normalisation(train_x)

    mlflow.set_experiment(cfg["experiment_name"])
    with mlflow.start_run(run_name="baseline"):
        t = cfg["training"]
        mlflow.log_params({**t, **cfg["features"], "seed": cfg["seed"],
                           "parameters": count_parameters(model)})
        model, history = run_epochs(model, train_x, val_x, t["epochs"], t["lr"], t["batch_size"])
        for step, (tr, va) in enumerate(history, 1):
            mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=step)
        save_model(model, out / "baseline.pt")
        mlflow.log_artifact(str(out / "baseline.pt"))
    print(f"Saved {out / 'baseline.pt'} ({count_parameters(model):,} parameters)")


if __name__ == "__main__":
    main()
