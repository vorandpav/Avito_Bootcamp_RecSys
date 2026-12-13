"""Same as baseline, but price -> log1p(price)."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_train, temporal_split

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

NUMERIC = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "day",
]
CATEGORICAL = ["category", "location_id"]
FEATURES = NUMERIC + CATEGORICAL
COLUMNS = ["search_id", "item_id", "target", *FEATURES]


def encode_categoricals(
    train: pd.DataFrame, val: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    val = val.copy()
    for col in CATEGORICAL:
        train[col] = train[col].astype("category")
        cats = train[col].cat.categories
        val[col] = pd.Categorical(val[col].where(val[col].isin(cats)), categories=cats)
    return train, val


def main() -> None:
    frame = load_train(COLUMNS)
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    out = {"features": FEATURES, "categorical": CATEGORICAL, "splits": {}}
    for split in ("A", "B"):
        train, val = temporal_split(frame, split)
        train, val = encode_categoricals(train, val)
        out["splits"][split] = {
            "train_X": train[FEATURES],
            "val_X": val[FEATURES],
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "val_meta": val[["search_id", "item_id", "pctr", "target"]].reset_index(
                drop=True
            ),
            "train_search_id": train["search_id"].to_numpy(),
        }
    with (ARTIFACTS / "features.pkl").open("wb") as f:
        pickle.dump(out, f)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
