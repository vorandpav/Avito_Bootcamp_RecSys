from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ID_DTYPES = {"search_id": "string", "item_id": "string"}

SPLIT_DAYS = {
    "A": (frozenset({0, 1, 2}), frozenset({3})),
    "B": (frozenset({0, 1, 2, 3}), frozenset({4})),
}


def load_train(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "train.csv", dtype=ID_DTYPES, usecols=columns)


def load_test(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "test.csv", dtype=ID_DTYPES, usecols=columns)


def temporal_split(
    frame: pd.DataFrame, split: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_days, val_days = SPLIT_DAYS[split]
    train = frame.loc[frame["day"].isin(train_days)].copy()
    val = frame.loc[frame["day"].isin(val_days)].copy()
    return train, val
