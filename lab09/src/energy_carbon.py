import torch
import torch.nn as nn

try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False


def estimate_training_and_inference_carbon(
    model: nn.Module,
    train_loader,
    device: torch.device = torch.device("cpu"),
    inference_runs: int = 200,
):
    """
    Task 6: Estimates energy and carbon for one training run (1 epoch) and one inference run
    using CodeCarbon, and returns explicit notes on why these figures are estimates.
    """
    print("\n=== Task 6: Energy & Carbon Estimation (CodeCarbon) ===")

    limitations = [
        "CodeCarbon estimates power draw via hardware counters (such as RAPL/NVML) or TDP/thermal models rather than calibrated wall-plug power meters.",
        "Carbon intensity (gCO2eq/kWh) relies on regional/grid mix lookup tables or average factors rather than real-time marginal grid dispatch data.",
        "Shared background OS processes, non-ML peripheral power, and short run durations introduce measurement noise and rounding limits.",
        "Single short training/inference runs do not capture amortised lifecycle emissions (hardware manufacturing, cooling PUE overhead, or multi-epoch retraining).",
    ]

    if not HAS_CODECARBON:
        print("  [Info] 'codecarbon' is not installed. Install with: pip install codecarbon")
        print("  Limitations of CodeCarbon estimates:")
        for item in limitations:
            print(f"    - {item}")
        return {"codecarbon_available": False, "limitations": limitations}

    # 1. One training run (1 epoch)
    train_model = model.to(device).train()
    optimizer = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_tracker = EmissionsTracker(project_name="lab9_train_one_epoch", save_to_file=False, log_level="error")
    train_tracker.start()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(train_model(x), y)
        loss.backward()
        optimizer.step()
    train_emissions_kg = train_tracker.stop()

    # 2. One inference run
    infer_model = train_model.eval()
    sample_x = torch.randn(1, 1, 28, 28, device=device)

    infer_tracker = EmissionsTracker(project_name="lab9_inference_run", save_to_file=False, log_level="error")
    infer_tracker.start()
    with torch.no_grad():
        for _ in range(inference_runs):
            _ = infer_model(sample_x)
    infer_emissions_kg = infer_tracker.stop()

    print(f"  Training (1 epoch) estimated emissions : {train_emissions_kg:.8f} kg CO2eq")
    print(f"  Inference ({inference_runs} samples) est. emissions: {infer_emissions_kg:.8f} kg CO2eq")
    print("  Why these are estimates:")
    for item in limitations:
        print(f"    - {item}")

    return {
        "codecarbon_available": True,
        "train_1epoch_kg_co2eq": train_emissions_kg,
        "inference_kg_co2eq": infer_emissions_kg,
        "inference_runs": inference_runs,
        "limitations": limitations,
    }