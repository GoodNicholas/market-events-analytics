from pathlib import Path
from functools import lru_cache
import pandas as pd
import joblib


BASE_DIR = Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def load_shares() -> pd.DataFrame:

    return pd.read_parquet(BASE_DIR / 'shares_processed.parquet')

@lru_cache(maxsize=1)
def load_first_models():

    return joblib.load(BASE_DIR / 'first_models.joblib')

@lru_cache(maxsize=1)
def load_second_models():

    return joblib.load(BASE_DIR / 'second_models.joblib')