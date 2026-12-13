"""log1p(price) + within-search ranks/z-scores for pctr and price."""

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
    "pctr_rank",
    "price_rank",
    "pctr_z",
    "price_z",
]
CATEGORICAL = ["category", "location_id"]
FEATURES = NUMERIC + CATEGORICAL
BASE_COLUMNS = [
    "search_id",
    "item_id",
    "target",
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
    "category",
    "location_id",
]


def add_listwise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    g = frame.groupby("search_id", sort=False)
    frame["pctr_rank"] = g["pctr"].rank(method="average", ascending=False)
    frame["price_rank"] = g["price"].rank(method="average", ascending=True)
    pctr_mean = g["pctr"].transform("mean")
    pctr_std = g["pctr"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["pctr_z"] = (frame["pctr"] - pctr_mean) / pctr_std
    price_mean = g["price"].transform("mean")
    price_std = g["price"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["price_z"] = (frame["price"] - price_mean) / price_std
    return frame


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
    frame = load_train(BASE_COLUMNS)
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    frame = add_listwise(frame)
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
