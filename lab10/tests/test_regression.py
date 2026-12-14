import os
import torch
from torchvision import datasets, transforms
from app.model_loader import FASHION_MEAN, FASHION_STD, load_model_once


def test_fixed_1000_test_images_accuracy_threshold():
    """
    Regression test on a fixed subset of 1,000 Fashion-MNIST test images.
    Threshold defaults to (Lab 8 accuracy - 0.02); override via LAB8_ACCURACY env var.
    """
    lab8_acc = float(os.getenv("LAB8_ACCURACY", "0.85"))
    threshold = lab8_acc - 0.02

    model, device = load_model_once(device=torch.device("cpu"))
    model.eval()

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MEAN,), (FASHION_STD,)),
    ])
    data_root = "./data" if os.path.exists("./data") else "../data"
    test_ds = datasets.FashionMNIST(data_root, train=False, download=True, transform=tfm)
    fixed_1000 = torch.utils.data.Subset(test_ds, list(range(1000)))
    loader = torch.utils.data.DataLoader(fixed_1000, batch_size=128, shuffle=False)

    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    acc = correct / total
    assert acc >= threshold, f"Regression failed: acc={acc:.4f} < threshold={threshold:.4f}"