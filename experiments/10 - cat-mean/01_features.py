"""Exp7 text + leave-one-out mean target by category and location."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_train, temporal_split

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

NUMERIC = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d", "day", "pctr_rank", "price_rank",
    "pctr_z", "price_z", "query_len", "title_len", "token_overlap",
    "char_overlap", "category_mean_target", "location_mean_target",
]
CATEGORICAL = ["category", "location_id"]
FEATURES = NUMERIC + CATEGORICAL
BASE_COLUMNS = [
    "search_id", "item_id", "target", "pctr", "price", "item_age_days",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d", "day", "category", "location_id", "query", "title",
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
    overlap = []
    for qt, tt in zip(query.str.split(), title.str.split(), strict=True):
        qs, ts = set(qt), set(tt)
        overlap.append(len(qs & ts) / max(len(qs), 1))
    frame["token_overlap"] = overlap
    q40, t40 = query.str.slice(0, 40), title.str.slice(0, 40)
    frame["char_overlap"] = [
        len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
        for a, b in zip(q40, t40, strict=True)
    ]
    return frame


def _loo(train: pd.DataFrame, val: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    global_mean = float(train["target"].mean())
    stats = train.groupby(col, sort=False)["target"].agg(["sum", "count"])
    seen_sum = train[col].map(stats["sum"])
    seen_cnt = train[col].map(stats["count"])
    train_enc = (seen_sum - train["target"]) / (seen_cnt - 1)
    train_enc = train_enc.where(seen_cnt > 1, global_mean)
    val_enc = val[col].map(stats["sum"] / stats["count"]).fillna(global_mean)
    return train_enc.astype(float), val_enc.astype(float)


def add_means(train: pd.DataFrame, val: pd.DataFrame):
    train, val = train.copy(), val.copy()
    train["category_mean_target"], val["category_mean_target"] = _loo(
        train, val, "category"
    )
    train["location_mean_target"], val["location_mean_target"] = _loo(
        train, val, "location_id"
    )
    return train, val


def encode_categoricals(train: pd.DataFrame, val: pd.DataFrame):
    train, val = train.copy(), val.copy()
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
        train, val = add_means(train, val)
        train, val = encode_categoricals(train, val)
        out["splits"][split] = {
            "train_X": train[FEATURES],
            "val_X": val[FEATURES],
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "val_meta": val[["search_id", "item_id", "pctr", "target"]].reset_index(drop=True),
            "train_search_id": train["search_id"].to_numpy(),
        }
    with (ARTIFACTS / "features.pkl").open("wb") as f:
        pickle.dump(out, f)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
