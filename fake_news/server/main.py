import logging
from contextlib import asynccontextmanager
from typing import List
from typing import Optional

import numpy as np
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict

from fake_news.model.tree_based import RandomForestModel
from fake_news.utils.features import construct_datapoint

logging.basicConfig(
    format="%(levelname)s - %(asctime)s - %(filename)s - %(message)s",
    level=logging.INFO
)
LOGGER = logging.getLogger(__name__)

MAX_BATCH_SIZE = 32


class Settings(BaseSettings):
    """Server configuration, read from environment variables or a `.env` file."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    model_dir: str = "model_checkpoints/random_forest"
    # Comma-separated list of allowed CORS origins
    allowed_origins: str = "*"
    max_statement_length: int = 2000

    @property
    def origins(self) -> List[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


settings = Settings()
_model: Optional[RandomForestModel] = None


def load_model() -> RandomForestModel:
    config = {
        "model_output_path": settings.model_dir,
        "featurizer_output_path": settings.model_dir,
        "evaluate": True,
    }
    return RandomForestModel(config)


def get_model() -> RandomForestModel:
    global _model
    if _model is None:
        try:
            _model = load_model()
        except (OSError, ValueError, KeyError) as e:
            LOGGER.error(f"Could not load model from {settings.model_dir}: {e}")
            raise HTTPException(status_code=503,
                                detail="Model is not available. Train it first with "
                                       "`dvc repro train-random-forest` and set MODEL_DIR.")
    return _model


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Try to load the model eagerly so the first request is fast, but keep the
    # server up (and /health reporting it) if the checkpoint is missing.
    try:
        get_model()
    except HTTPException:
        pass
    yield


app = FastAPI(title="Fake News Detector API",
              description="Classifies short political statements as likely real or fake.",
              version="1.1.0",
              lifespan=lifespan)

# Browsers reject `allow_credentials=True` together with a wildcard origin, so
# credentials are only enabled when explicit origins are configured.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials="*" not in settings.origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Statement(BaseModel):
    text: str = Field(..., description="The statement to check")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be empty")
        if len(value) > settings.max_statement_length:
            raise ValueError(f"text must be at most {settings.max_statement_length} characters")
        return value


class Statements(BaseModel):
    texts: List[Statement] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    label: int = Field(..., description="1 if the statement is predicted real, 0 if fake")
    probs: List[float] = Field(..., description="[P(fake), P(real)]")
    verdict: str = Field(..., description='"real" or "fake"')
    confidence: float = Field(..., description="Probability of the predicted class")


class BatchPrediction(BaseModel):
    predictions: List[Prediction]


def to_prediction(probs: np.ndarray) -> Prediction:
    label = int(np.argmax(probs))
    return Prediction(label=label,
                      probs=[float(p) for p in probs],
                      verdict="real" if label == 1 else "fake",
                      confidence=float(probs[label]))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/api/predict-fakeness", response_model=Prediction)
def predict_fakeness(statement: Statement):
    model = get_model()
    probs = model.predict([construct_datapoint(statement.text)])
    prediction = to_prediction(probs[0])
    LOGGER.info(prediction)
    return prediction


@app.post("/api/predict-fakeness/batch", response_model=BatchPrediction)
def predict_fakeness_batch(statements: Statements):
    model = get_model()
    datapoints = [construct_datapoint(s.text) for s in statements.texts]
    probs = model.predict(datapoints)
    return BatchPrediction(predictions=[to_prediction(row) for row in probs])
