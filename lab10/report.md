# Lab 10 Operational Notes & MLOps Policy

## 1. Schemas (Task 1)
* **Input Schema:** `28x28` grayscale `float32` normalized image (`784` values within `[-5.0, 5.0]`, no `NaN`/`Inf`).
* **Output Schema:** `10` class probabilities summing to `1.0` (`[0..9]`), alongside `predicted_class`, `confidence`, and `latency_ms`.

## 2. Online Load Test vs. Lab 9 Offline Comparison (Task 4)
* Under increasing concurrency (`1`, `10`, `50`, `100` users), HTTP/serialization overhead, FastAPI/Uvicorn request queuing, and CPU thread contention raise online `p50`, `p95`, and `p99` latencies above Lab 9's direct single-process offline measurements, with tail latency (`p95`/`p99`) rising sharply once concurrency saturates available CPU cores.

## 3. Retraining Trigger Policy (Task 6)
* **Trigger Conditions:** Retraining is triggered if **either** of the following occurs:
  1. A drift alert (`KS p-value < 0.01` or `PSI > 0.2`) fires for **3 consecutive days**, **or**
  2. Monitored model accuracy drops by **more than 5%** (`> 0.05` / `> 5 percentage points`) relative to the validated baseline.

## 4. Two Sources of Hidden Technical Debt (Task 6)
1. **Training–Serving Skew & Silent Preprocessing Drift:** Relying on hard-coded normalization constants or unversioned preprocessing scripts outside the serialized model artifact can cause subtle discrepancies between offline evaluation and live `/predict` requests.
2. **Unbounded Log & Artifact Growth Without Retention/Labeling Loops:** Appending every request to `logs/requests.jsonl` without rotation/archiving, combined with lacking ground-truth labels in production, degrades observability and delays accurate drift/retraining decisions over time.