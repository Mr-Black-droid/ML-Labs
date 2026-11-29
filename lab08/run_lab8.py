import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.manual_quant import run_manual_quantization_analysis
from src.ptq_quant import select_quant_backend, apply_dynamic_quantization, apply_static_quantization
from src.onnx_export import export_and_verify_onnx
from src.variants import BaselineCNN, train_baseline, build_and_evaluate_all_variants


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = select_quant_backend()
    print(f"Selected quantization backend: {backend} | Training device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    baseline = BaselineCNN().to(device)
    train_baseline(baseline, train_loader, device, epochs=6, lr=1e-3)

    # Task 1: Manual 8/4/2-bit symmetric quantization + per-tensor vs per-channel MSE
    run_manual_quantization_analysis(baseline.conv2.weight)

    # Task 2: Dynamic PTQ
    apply_dynamic_quantization(baseline, test_loader, backend=backend)

    # Task 3: Static PTQ calibrated on 500 real training images
    apply_static_quantization(baseline, train_loader, test_loader, num_calib_images=500, backend=backend)

    # Task 4: ONNX export, < 1e-4 numerical verification & ONNX Runtime latency
    export_and_verify_onnx(baseline, onnx_path="baseline_fp32.onnx", tol=1e-4)

    # Task 5: 7-variant table & accuracy vs latency/size plots
    build_and_evaluate_all_variants(baseline, train_loader, test_loader, device)


if __name__ == "__main__":
    main()