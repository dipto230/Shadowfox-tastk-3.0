import pandas as pd
from .config import RAW_DIR, RAW_FILENAME




def load_raw(path: str = None) -> pd.DataFrame:
"""Load raw CSV. If path is None, use default in config."""
if path is None:
path = RAW_DIR / RAW_FILENAME
return pd.read_csv(path)