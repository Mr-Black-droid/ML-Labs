# Model card: pump anomaly autoencoder

- **Task:** flag pump recordings that differ from normal operation.
- **Model:** dense autoencoder, score = reconstruction error. Deployed file: `artifacts/pruned_int8.onnx`.
- **Training data:** normal pump clips only (see `data_card.md`).
- **Intended use:** a course project and an early-warning aid. Not a safety system.
- **Limitations:** thresholds are per machine ID, so a new pump needs its own normal recordings. Changes in background noise or microphone position can raise false alarms.

## Results
Measured on an Intel 7th-gen i3, one thread, on the DCASE 2020 pump test set (means over 4 machine IDs).
At the alarm threshold, the INT8 model detects about 36% of anomalous clips.

| Model | Mean AUC | Mean pAUC | Macro F1 | FPR | Size (MB) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| baseline FP32 |0.732 |0.613 |0.590 |0.062 |1.092 |32.55 |
| pruned FP32 |0.722 |0.610 |0.595 |0.070 |0.691 |25.46 |
| pruned INT8 |0.720 |0.610 |0.596 |0.073 |0.232 |24.75 |
