"""Exp7 + richer text: substr, digits, title/query ratio."""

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
    "query_len",
    "title_len",
    "token_overlap",
    "char_overlap",
    "query_in_title",
    "title_query_ratio",
    "query_digit_share",
    "title_digit_share",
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
    "query",
    "title",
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


def add_text(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    query = frame["query"].fillna("").astype(str).str.lower()
    title = frame["title"].fillna("").astype(str).str.lower()
    frame["query_len"] = query.str.len()
    frame["title_len"] = title.str.len()
    q_tokens = query.str.split()
    t_tokens = title.str.split()
    overlap = []
    for qt, tt in zip(q_tokens, t_tokens, strict=True):
        qs, ts = set(qt), set(tt)
        overlap.append(len(qs & ts) / max(len(qs), 1))
    frame["token_overlap"] = overlap
    # cheap char Jaccard on first 40 chars
    q40 = query.str.slice(0, 40)
    t40 = title.str.slice(0, 40)
    frame["char_overlap"] = [
        len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
        for a, b in zip(q40, t40, strict=True)
    ]
    frame["query_in_title"] = [
        1.0 if q and q in t else 0.0 for q, t in zip(query, title, strict=True)
    ]
    frame["title_query_ratio"] = (frame["title_len"] + 1) / (frame["query_len"] + 1)
    frame["query_digit_share"] = query.str.count(r"\d") / (frame["query_len"] + 1)
    frame["title_digit_share"] = title.str.count(r"\d") / (frame["title_len"] + 1)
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
    frame = add_text(frame)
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
