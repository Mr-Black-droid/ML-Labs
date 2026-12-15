# Pump acoustic anomaly detection

Student: Tadiwanashe Alvin Munemo (70712). Proposal: [`lab06/report.md`](../lab06/report.md).

## Data
Download `dev_data_pump.zip` from https://zenodo.org/records/3678171 and extract it so that you have
`ML-Labs/data/pump/train/` and `ML-Labs/data/pump/test/`. `data/` is git-ignored.

## Run (from the `lab11/` folder)
```
pip install -r ../requirements.txt
python -m pytest
python -m src.train        # baseline autoencoder, logged to MLflow
python -m src.compress     # prune, fine-tune, export ONNX, quantise to INT8
python -m src.evaluate     # AUC, pAUC, F1, FPR -> artifacts/results.json
python -m src.benchmark    # latency and size -> artifacts/benchmark.json
python -m src.detect ../data/pump/test/anomaly_id_00_00000000.wav
```
Settings are in `configs/pump.yaml`.
