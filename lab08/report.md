# Lab 8 Report: Quantization and Export

## 1. Manual Quantization Error Analysis (Task 1)
Symmetric quantization ($\text{zero-point} = 0$, $\text{scale} = \max(|w|) / (2^{b-1} - 1)$) across **8-bit**, **4-bit**, and **2-bit** precisions demonstrates a sharp increase in Mean Squared Error (MSE) as bit width shrinks. Per-channel scaling (one scale factor per output channel along `ch_axis=0`) reduces MSE compared to per-tensor scaling because outlier weights in one channel no longer force a coarse quantization step onto smaller-magnitude channels.

## 2. Dynamic & Static Quantization + Calibration Rationale (Tasks 2 & 3)
* **Backend:** `fbgemm` on Intel/AMD x86 CPUs; `qnnpack` on Apple Silicon / ARM CPUs.
* **Dynamic Quantization:** Quantizes weights ahead of time and quantizes activations dynamically at runtime.
* **Static Quantization (500 Real Training Images):** Uses observers on 500 real training images to pre-compute activation scales and zero-points, avoiding dynamic activation quantization overhead during inference. Real data is essential during calibration so observed activation ranges and distributions match actual inputs rather than synthetic/random noise, preventing severe clipping or wasted dynamic range.

## 3. ONNX Export & ONNX Runtime Validation (Task 4)
The model is exported via `torch.onnx.export` in evaluation mode, checked against PyTorch outputs within `< 1e-4` maximum absolute difference, and benchmarked in ONNX Runtime (`CPUExecutionProvider`) after warm-up iterations.

## 4. Variants Comparison Table & Deployment Selection (Task 5)

| Variant | Accuracy | Size | Latency | Target Deployment Tier & Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **baseline** | Highest FP32 reference | Largest | Slower CPU | **Cloud** (when peak accuracy and high-throughput batching are prioritized) |
| **pruned** | Slight drop after fine-tune | Fewer non-zeros / sparse | Similar on dense CPU | Intermediate compression step; needs structured/sparse support for speedups |
| **distilled** | Competitive at smaller scale | Compact | Fast | Compact student architecture trained with teacher soft targets ($T=4, \alpha=0.5$) |
| **dynamic quant** | Close to baseline | Smaller weights | Moderate | Lightweight PTQ option when weights dominate memory and activations vary dynamically |
| **static quant** | Close to baseline | Smaller weights | Faster than dynamic | **Edge** (strong balance of accuracy, low latency, and pre-calibrated activation overhead) |
| **pruned+quant** | Larger approx. trade-off | Very small | Fast (with support) | Combines sparsity and low-bit representation for tight storage budgets |
| **distilled+quant** | Strong accuracy per byte/ms | Smallest | Fastest | **Mobile & TinyML** (minimal footprint and fast inference under strict memory/power limits) |