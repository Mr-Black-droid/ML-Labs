import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.latency_bench import FashionMNISTCNN, quick_train_cnn, measure_single_sample_latency
from src.scaling_bench import benchmark_batch_throughput, benchmark_thread_speedup
from src.roofline_bench import run_roofline_experiment
from src.energy_carbon import estimate_training_and_inference_carbon
from src.ort_compare import compare_pytorch_vs_onnxruntime


def main():
    seed = 42
    warmup = 10
    repetitions = 100
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Lab 9 on primary device: {device} (seed={seed}, warmup={warmup}, reps={repetitions})")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)

    model = FashionMNISTCNN()
    quick_train_cnn(model, train_loader, device=device, epochs=1, lr=1e-3)

    # Task 1 & Task 2: Single-sample p50, p95, p99, cold-start & histogram
    measure_single_sample_latency(model, warmup=warmup, repetitions=repetitions, seed=seed, device=device)

    # Task 3: Batch size throughput scaling [1, 2, 4, 8, 16, 32, 64, 128]
    benchmark_batch_throughput(
        model,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
        warmup=warmup,
        repetitions=repetitions,
        seed=seed,
        device=device,
    )

    # Task 4: CPU thread scaling [1, 2, 4, 8, max] vs ideal linear speedup
    benchmark_thread_speedup(model, warmup=warmup, repetitions=repetitions, seed=seed)

    # Task 5: Roofline experiment (GEMM [128..2048] + element-wise add)
    # Set published_peak_gflops and published_peak_bw_gbps to your CPU's specs if desired.
    run_roofline_experiment(
        gemm_sizes=(128, 256, 512, 1024, 2048),
        published_peak_gflops=None,
        published_peak_bw_gbps=None,
        warmup=warmup,
        repetitions=50,
        seed=seed,
        device=torch.device("cpu"),
    )

    # Task 6: CodeCarbon energy/carbon estimate for one training run and one inference run
    estimate_training_and_inference_carbon(model, train_loader, device=device, inference_runs=200)

    # Task 7: PyTorch vs. ONNX Runtime under identical protocol
    compare_pytorch_vs_onnxruntime(model, warmup=warmup, repetitions=repetitions, seed=seed)


if __name__ == "__main__":
    main()