from typing import List
from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """
    Input schema: 28x28 grayscale float32 normalized image.
    Accepts either a nested 28x28 list or a flat list of 784 floats.
    """
    image: List = Field(..., description="28x28 grayscale float32 normalized image (or flat 784 values)")

    @field_validator("image")
    @classmethod
    def validate_image_shape_and_values(cls, v: List) -> List[float]:
        # Flatten and track structure to enforce strict 28x28 (784 elements)
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError("Input 'image' must be a non-empty list representing 28x28.")

        flat: List[float] = []
        if len(v) == 28 and all(isinstance(row, list) for row in v):
            for row in v:
                if len(row) != 28:
                    raise ValueError(f"Each row in 28x28 image must have length 28, got {len(row)}.")
                for val in row:
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        raise ValueError("All pixel values must be numeric (float32).")
                    flat.append(float(val))
        elif len(v) == 784 and all(not isinstance(item, list) for item in v):
            for val in v:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError("All pixel values must be numeric (float32).")
                flat.append(float(val))
        else:
            raise ValueError(
                f"Invalid input shape: expected 28x28 (or flat length 784), got top-level length {len(v)}."
            )

        # Normalized Fashion-MNIST values typically sit roughly within [-2.5, 5.0];
        # reject NaN/Inf or extreme out-of-range values
        for idx, x in enumerate(flat):
            if x != x or x in (float("inf"), float("-inf")):
                raise ValueError(f"Pixel at index {idx} is NaN or Inf.")
            if x < -5.0 or x > 5.0:
                raise ValueError(
                    f"Pixel at index {idx} has value {x:.4f} outside valid normalized range [-5.0, 5.0]."
                )

        return flat


class PredictResponse(BaseModel):
    probabilities: List[float] = Field(..., min_length=10, max_length=10)
    predicted_class: int
    confidence: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str