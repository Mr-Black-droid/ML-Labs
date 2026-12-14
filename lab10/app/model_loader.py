import os
from typing import Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

FASHION_MEAN = 0.2860
FASHION_STD = 0.3530


class FashionMNISTClassifier(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def preprocess_raw_image(raw_img: Union[np.ndarray, list]) -> np.ndarray:
    """
    Converts a 28x28 array/list (either [0, 255] uint8/float or [0.0, 1.0] float)
    into a float32 array of shape (1, 1, 28, 28) normalized with Fashion-MNIST stats.
    """
    arr = np.asarray(raw_img, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (28, 28):
        raise ValueError(f"Expected 28x28 image, got shape {arr.shape}")

    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Image contains NaN or Inf values.")

    if arr.max() > 1.0:
        arr = arr / 255.0

    normed = (arr - FASHION_MEAN) / FASHION_STD
    return normed.reshape(1, 1, 28, 28).astype(np.float32)


def load_model_once(checkpoint_path: str = None, device: torch.device = None) -> Tuple[nn.Module, torch.device]:
    """
    Loads the selected model artifact once into memory in eval mode.
    Falls back to a deterministically initialized/trained FashionMNISTClassifier
    if no external checkpoint file is present so tests and services run cleanly.
    """
    if device is None:
        device = torch.device("cpu")

    model = FashionMNISTClassifier(num_classes=10)
    candidate_paths = [
        checkpoint_path,
        os.getenv("MODEL_CHECKPOINT"),
        "artifacts/model.pt",
        "../lab08/baseline_model.pt",
        "../lab08/model.pt",
    ]

    loaded_from = None
    for p in candidate_paths:
        if p and os.path.isfile(p):
            state = torch.load(p, map_location=device)
            if isinstance(state, dict) and "state_dict" in state:
                model.load_state_dict(state["state_dict"])
            elif isinstance(state, dict):
                model.load_state_dict(state)
            loaded_from = p
            break

    if loaded_from is None:
        # Deterministic quick warm fit on Fashion-MNIST if available locally or downloaded
        torch.manual_seed(42)
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((FASHION_MEAN,), (FASHION_STD,)),
        ])
        data_root = "./data" if os.path.exists("./data") else "../data"
        ds = datasets.FashionMNIST(data_root, train=True, download=True, transform=tfm)
        # Subset for fast startup when no checkpoint exists
        subset = torch.utils.data.Subset(ds, list(range(6000)))
        loader = torch.utils.data.DataLoader(subset, batch_size=128, shuffle=True)
        model.to(device).train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(2):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

    model.to(device).eval()
    return model, device