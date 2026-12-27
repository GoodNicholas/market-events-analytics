import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TypedDict

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

BASE_DIR = Path(__file__).resolve().parents[1]
FIRST_MODELS_SHA256 = "265d91f9b8b345af3999220d10c874b399dff45d10de700c255c54176424712d"
SECOND_MODELS_SHA256 = "0a8a55158009a2ed7f994182e8c75f71515d9e3d6a75d4861ff357f7f7f56b42"


class Regressor(Protocol):
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...


class Scaler(Protocol):
    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]: ...


class ModelBundle(TypedDict):
    features: list[str]
    models: dict[str, tuple[Regressor, Scaler]]


@lru_cache(maxsize=1)
def load_shares() -> pd.DataFrame:
    return pd.read_parquet(BASE_DIR / "shares_processed.parquet")


def _load_models(path: Path, expected_sha256: str) -> ModelBundle:
    # Проверяем байты до десериализации и читаем модель из того же файла.
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise RuntimeError(f"Контрольная сумма модели {path.name} не совпадает")
        stream.seek(0)
        bundle: ModelBundle = joblib.load(stream)
    return bundle


@lru_cache(maxsize=1)
def load_first_models() -> ModelBundle:
    return _load_models(BASE_DIR / "first_models.joblib", FIRST_MODELS_SHA256)


@lru_cache(maxsize=1)
def load_second_models() -> ModelBundle:
    return _load_models(BASE_DIR / "second_models.joblib", SECOND_MODELS_SHA256)
