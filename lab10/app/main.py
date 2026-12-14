import time
from contextlib import asynccontextmanager
import numpy as np
import torch
from fastapi import FastAPI, HTTPException

from .model_loader import load_model_once
from .monitoring import RequestLogger
from .schemas import HealthResponse, PredictRequest, PredictResponse

STATE = {
    "model": None,
    "device": torch.device("cpu"),
    "logger": RequestLogger("logs/requests.jsonl"),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup
    model, device = load_model_once(device=torch.device("cpu"))
    STATE["model"] = model
    STATE["device"] = device
    yield
    STATE["model"] = None


app = FastAPI(title="Fashion-MNIST Inference Service", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if STATE["model"] is not None else "unavailable",
        model_loaded=STATE["model"] is not None,
        device=str(STATE["device"]),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model = STATE.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    flat = req.image
    if len(flat) != 784:
        raise HTTPException(status_code=400, detail=f"Expected 784 normalized float32 values, got {len(flat)}.")

    arr = np.asarray(flat, dtype=np.float32)
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise HTTPException(status_code=400, detail="Input contains NaN or Inf values.")
    if arr.min() < -5.0 or arr.max() > 5.0:
        raise HTTPException(
            status_code=400,
            detail=f"Input values out of allowed normalized range [-5.0, 5.0]: min={arr.min():.3f}, max={arr.max():.3f}.",
        )

    tensor = torch.from_numpy(arr.reshape(1, 1, 28, 28)).to(STATE["device"])

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])

    STATE["logger"].log_request(
        flat_pixels=flat,
        prediction=pred_class,
        confidence=confidence,
        latency_ms=latency_ms,
    )

    return PredictResponse(
        probabilities=[float(p) for p in probs],
        predicted_class=pred_class,
        confidence=confidence,
        latency_ms=float(latency_ms),
    )