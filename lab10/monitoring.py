import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Dict, Any, List
import numpy as np
from scipy.stats import ks_2samp


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """
    Computes Population Stability Index (PSI) between 1D reference and current arrays.
    PSI > 0.20 indicates substantial distribution shift.
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    if ref.size == 0 or cur.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.percentile(ref, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Ensure strictly increasing edges if quantiles repeat
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref.size, 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(cur.size, 1), eps, 1.0)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def detect_drift(
    reference_values: np.ndarray,
    recent_values: np.ndarray,
    p_threshold: float = 0.01,
    psi_threshold: float = 0.20,
) -> Dict[str, Any]:
    """
    Runs two-sample Kolmogorov-Smirnov test (ks_2samp) and PSI.
    Triggers an alert if p_value < 0.01 or PSI > 0.2.
    """
    ref = np.asarray(reference_values, dtype=np.float64).ravel()
    cur = np.asarray(recent_values, dtype=np.float64).ravel()

    ks_stat, p_val = ks_2samp(ref, cur)
    psi_val = compute_psi(ref, cur)

    alert = bool((p_val < p_threshold) or (psi_val > psi_threshold))
    reasons: List[str] = []
    if p_val < p_threshold:
        reasons.append(f"KS p-value ({p_val:.4e}) < {p_threshold}")
    if psi_val > psi_threshold:
        reasons.append(f"PSI ({psi_val:.4f}) > {psi_threshold}")

    return {
        "ks_statistic": float(ks_stat),
        "ks_p_value": float(p_val),
        "psi": float(psi_val),
        "alert": alert,
        "reasons": reasons,
    }


class RequestLogger:
    """
    Appends one JSON record per inference request to logs/requests.jsonl:
    time, input_hash, prediction, confidence, latency_ms.
    """

    def __init__(self, log_path: str = "logs/requests.jsonl"):
        self.log_path = log_path
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    @staticmethod
    def hash_flat_image(flat_pixels: List[float]) -> str:
        arr = np.asarray(flat_pixels, dtype=np.float32)
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def log_request(
        self,
        flat_pixels: List[float],
        prediction: int,
        confidence: float,
        latency_ms: float,
    ) -> Dict[str, Any]:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": self.hash_flat_image(flat_pixels),
            "prediction": int(prediction),
            "confidence": float(confidence),
            "latency_ms": float(latency_ms),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record