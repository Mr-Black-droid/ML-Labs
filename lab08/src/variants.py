import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.utils.prune as prune
import matplotlib.pyplot as plt

from .ptq_quant import (
    select_quant_backend,
    apply_dynamic_quantization,
    apply_static_quantization,
    evaluate_model,
    measure_model_size_mb,
    benchmark_latency_ms,
)


class BaselineCNN(nn.Module):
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


class DistilledStudentCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 48)
        self.fc2 = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_baseline(model: nn.Module, train_loader, device: torch.device, epochs: int = 6, lr: float = 1e-3):
    model.to(device).train()
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()


def train_distilled(student: nn.Module, teacher: nn.Module, train_loader, device: torch.device,
                    epochs: int = 6, lr: float = 1e-3, T: float = 4.0, alpha: float = 0.5):
    student.to(device).train()
    teacher.to(device).eval()
    opt = optim.Adam(student.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            s_logits = student(x)
            with torch.no_grad():
                t_logits = teacher(x)
            kl = F.kl_div(
                F.log_softmax(s_logits / T, dim=1),
                F.softmax(t_logits / T, dim=1),
                reduction="batchmean",
            )
            loss = alpha * ce(s_logits, y) + (1.0 - alpha) * (T ** 2) * kl
            loss.backward()
            opt.step()


def prune_model_global(model: nn.Module, train_loader, device: torch.device, amount: float = 0.5, finetune_epochs: int = 2):
    pruned = copy.deepcopy(model).to(device)
    to_prune = [(m, "weight") for _, m in pruned.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(to_prune, pruning_method=prune.L1Unstructured, amount=amount)

    opt = optim.Adam(pruned.parameters(), lr=5e-4)
    crit = nn.CrossEntropyLoss()
    pruned.train()
    for _ in range(finetune_epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(pruned(x), y)
            loss.backward()
            opt.step()

    for m, name in to_prune:
        prune.remove(m, name)
    return pruned


def build_and_evaluate_all_variants(baseline_model: nn.Module, train_loader, test_loader, device: torch.device):
    """
    Evaluates baseline, pruned, distilled, dynamic quant, static quant,
    pruned+quant, and distilled+quant, then plots accuracy vs. latency and size.
    """
    backend = select_quant_backend()
    cpu = torch.device("cpu")

    base_cpu = copy.deepcopy(baseline_model).to(cpu).eval()
    base_row = {
        "variant": "baseline",
        "acc": evaluate_model(base_cpu, test_loader, cpu),
        "size_mb": measure_model_size_mb(base_cpu, "v_base.pt"),
        "latency_ms": benchmark_latency_ms(base_cpu),
    }

    pruned_model = prune_model_global(baseline_model, train_loader, device, amount=0.5, finetune_epochs=2).to(cpu).eval()
    pruned_row = {
        "variant": "pruned",
        "acc": evaluate_model(pruned_model, test_loader, cpu),
        "size_mb": measure_model_size_mb(pruned_model, "v_pruned.pt"),
        "latency_ms": benchmark_latency_ms(pruned_model),
    }

    distilled_model = DistilledStudentCNN()
    train_distilled(distilled_model, baseline_model, train_loader, device, epochs=6, T=4.0, alpha=0.5)
    distilled_cpu = distilled_model.to(cpu).eval()
    distilled_row = {
        "variant": "distilled",
        "acc": evaluate_model(distilled_cpu, test_loader, cpu),
        "size_mb": measure_model_size_mb(distilled_cpu, "v_distilled.pt"),
        "latency_ms": benchmark_latency_ms(distilled_cpu),
    }

    _, dyn_stats = apply_dynamic_quantization(base_cpu, test_loader, backend=backend)
    dyn_row = {
        "variant": "dynamic quant",
        "acc": dyn_stats["acc"],
        "size_mb": dyn_stats["size_mb"],
        "latency_ms": dyn_stats["latency_ms"],
    }

    _, stat_stats = apply_static_quantization(base_cpu, train_loader, test_loader, num_calib_images=500, backend=backend)
    stat_row = {
        "variant": "static quant",
        "acc": stat_stats["acc"],
        "size_mb": stat_stats["size_mb"],
        "latency_ms": stat_stats["latency_ms"],
    }

    _, pq_stats = apply_dynamic_quantization(pruned_model, test_loader, backend=backend)
    pruned_quant_row = {
        "variant": "pruned+quant",
        "acc": pq_stats["acc"],
        "size_mb": pq_stats["size_mb"],
        "latency_ms": pq_stats["latency_ms"],
    }

    _, dq_stats = apply_static_quantization(distilled_cpu, train_loader, test_loader, num_calib_images=500, backend=backend)
    distilled_quant_row = {
        "variant": "distilled+quant",
        "acc": dq_stats["acc"],
        "size_mb": dq_stats["size_mb"],
        "latency_ms": dq_stats["latency_ms"],
    }

    table = [base_row, pruned_row, distilled_row, dyn_row, stat_row, pruned_quant_row, distilled_quant_row]

    print("\n=== Task 5: Unified Model Variants Comparison Table ===")
    print("| Variant         | Accuracy (%) | Disk Size (MB) | CPU Latency (ms) |")
    print("|-----------------|--------------|----------------|------------------|")
    for r in table:
        print(f"| {r['variant']:<15} | {r['acc']:>11.2f}% | {r['size_mb']:>13.3f} | {r['latency_ms']:>15.3f} |")

    names = [r["variant"] for r in table]
    accs = [r["acc"] for r in table]
    sizes = [r["size_mb"] for r in table]
    lats = [r["latency_ms"] for r in table]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.scatter(lats, accs, s=80, color="#1f77b4")
    for i, label in enumerate(names):
        ax1.annotate(label, (lats[i], accs[i]), textcoords="offset points", xytext=(5, 5), fontsize=8.5)
    ax1.set_title("Accuracy vs. CPU Latency")
    ax1.set_xlabel("Latency (ms / sample)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.scatter(sizes, accs, s=80, color="#d62728")
    for i, label in enumerate(names):
        ax2.annotate(label, (sizes[i], accs[i]), textcoords="offset points", xytext=(5, 5), fontsize=8.5)
    ax2.set_title("Accuracy vs. Model Disk Size")
    ax2.set_xlabel("Disk Size (MB)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("accuracy_tradeoffs.png", dpi=150)
    print("Saved trade-off plots to accuracy_tradeoffs.png")

    return table