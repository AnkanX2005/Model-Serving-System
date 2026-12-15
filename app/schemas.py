"""Request / response shapes (the API "contract").

Pydantic validates incoming JSON *before* our code runs.  If a client sends
text instead of numbers, or forgets the "features" key, FastAPI automatically
answers HTTP 422 with a helpful message, and our model never sees bad data.
"""
from __future__ import annotations

from typing import Annotated, Dict, List

from pydantic import BaseModel, ConfigDict, Field

# A float that refuses NaN and +/-Infinity.  Those values would silently poison
# many models, so we reject them at the door.
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    """One sample: an ordered list of feature values."""

    model_config = ConfigDict(extra="forbid")  # unknown keys -> 422, not ignored

    features: List[FiniteFloat] = Field(
        ...,
        min_length=1,
        description="Feature values in the order given by GET /model/info.",
        examples=[[0.0] * 30],
    )


class BatchPredictRequest(BaseModel):
    """Many samples at once (already a batch, so it skips the micro-batcher)."""

    model_config = ConfigDict(extra="forbid")

    instances: List[List[FiniteFloat]] = Field(..., min_length=1)


class Prediction(BaseModel):
    """The model's answer for one sample."""

    label: int = Field(description="Predicted class index.")
    label_name: str = Field(description="Human-readable class name.")
    probability: float = Field(description="Probability of the predicted class.")
    probabilities: Dict[str, float] = Field(description="Probability per class.")


class PredictResponse(Prediction):
    model_version: str
    latency_ms: float = Field(description="Server-side time to produce this answer.")


class BatchPredictResponse(BaseModel):
    predictions: List[Prediction]
    model_version: str
    latency_ms: float


class ModelInfo(BaseModel):
    version: str
    model_type: str
    backend: str
    n_features: int
    feature_names: List[str]
    class_names: List[str]
    trained_at: str
    metrics: Dict[str, float]
    batching_enabled: bool
    max_batch_size: int
    max_wait_ms: float
    shadow_backend: str | None = None
