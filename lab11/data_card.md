# Data card: DCASE 2020 Task 2, pump (development set)

- **Source:** https://zenodo.org/records/3678171 (pump recordings come from the MIMII dataset). Check the licence on that page before redistributing.
- **Content:** 10 s, single-channel, 16 kHz WAV clips of real pumps with factory noise mixed in. Machine IDs 00, 02, 04, 06.
- **Labels:** machine ID and condition (normal/anomaly) are in the file name. `train/` holds normal clips only.
- **Splits:** `train/` is split 90/10 into train/validation per machine ID (seed 42). `test/` is used only for evaluation.
- **Preprocessing:** 128-band log-mel (FFT 1024, hop 512), 5-frame windows, per-band standardisation from training data (stored inside the model).
- **Limitations:** few machines, one recording setup, anomalies from deliberate damage. Results may not transfer to other pumps or sites.
