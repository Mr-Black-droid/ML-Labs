"""Config loading and DCASE 2020 Task 2 file indexing / splitting."""
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .features import file_windows

PROJECT_DIR = Path(__file__).resolve().parents[1]
NAME = re.compile(r"(normal|anomaly)_id_(\d+)_\d+\.wav$")


def load_config(path):
    path = Path(path)
    with open(path if path.is_absolute() else PROJECT_DIR / path) as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((PROJECT_DIR / value).resolve())
    return cfg


def index_folder(folder):
    """Return [(path, machine_id, is_anomaly)] parsed from the file names."""
    items = []
    for path in sorted(Path(folder).glob("*.wav")):
        match = NAME.search(path.name)
        if match:
            items.append((path, match.group(2), int(match.group(1) == "anomaly")))
    if not items:
        raise FileNotFoundError(f"No DCASE-style .wav files in {folder}")
    return items


def split_train_val(cfg):
    """Split the normal-only train/ folder per machine ID. test/ is never touched here."""
    by_id = defaultdict(list)
    for path, machine_id, anomaly in index_folder(Path(cfg["paths"]["data_dir"]) / "train"):
        if anomaly:
            raise ValueError(f"Anomalous file found in train/: {path}")
        by_id[machine_id].append(path)
    rng = random.Random(cfg["seed"])
    train, val = [], {}
    for machine_id, files in sorted(by_id.items()):
        rng.shuffle(files)
        n_val = max(1, int(len(files) * cfg["training"]["val_fraction"]))
        val[machine_id] = files[:n_val]
        train.extend(files[n_val:])
    return train, val


def stack_windows(files, cfg, hop=1):
    """All windows of all files in one array, without holding two copies in RAM."""
    # .copy() matters: a [::hop] view would keep every skipped window in memory
    parts = [file_windows(f, cfg["features"])[::hop].copy() for f in files]
    out = np.empty((sum(map(len, parts)), parts[0].shape[1]), dtype=np.float32)
    end = 0
    for i, part in enumerate(parts):
        out[end:end + len(part)] = part
        end += len(part)
        parts[i] = None
    return out
