import numpy as np
from app.monitoring import detect_drift


def main():
    rng = np.random.default_rng(42)
    # Training reference pixel distribution (normalized Fashion-MNIST-like)
    ref_pixels = rng.normal(loc=0.0, scale=1.0, size=5000)

    # 1. No-drift batch
    normal_batch = rng.normal(loc=0.0, scale=1.0, size=1000)
    res_normal = detect_drift(ref_pixels, normal_batch)
    print("Normal batch drift check :", res_normal)

    # 2. Simulated drift batch (shifted mean + scaled variance)
    shifted_batch = rng.normal(loc=1.35, scale=1.6, size=1000)
    res_drift = detect_drift(ref_pixels, shifted_batch)
    print("Shifted batch drift check:", res_drift)
    if res_drift["alert"]:
        print("ALERT TRIGGERED:", "; ".join(res_drift["reasons"]))


if __name__ == "__main__":
    main()