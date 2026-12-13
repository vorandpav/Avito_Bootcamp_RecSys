"""How far pCTR sits from the card itself.

The auxiliary tree predicts logit(pctr) and never sees a column built from
pctr, nor the action label. Batch folds include test searches. Causal folds
stay inside train; test would be scored by a model fit on all train rows.
"""

import gc
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
EXP25 = ROOT.parent / "25 - pctr-context" / "artifacts"
CE_TRAIN = ROOT.parent.parent / "submission_2" / "artifacts" / "ce_train.npy"
CE_TRAIN_META = ROOT.parent.parent / "submission_2" / "artifacts" / "ce_train_meta.json"
CE_TEST = ROOT.parent.parent / "submission_2" / "artifacts" / "ce_test.npy"
CE_TEST_META = ROOT.parent.parent / "submission_2" / "artifacts" / "ce_test_meta.json"
AUX_ROUNDS = 100
AUX_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": 2026,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}
AUX = [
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
    "query_len",
    "title_len",
    "token_overlap",
    "char_overlap",
    "category",
    "location_id",
    "ce_logit",
    "ce_rank",
    "ce_z",
    "ce_gap",
    "ce_minmax",
]
LOG_COLS = [
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
]
CATEGORICAL = ["category", "location_id"]
RAW = [
    "search_id",
    "item_id",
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
BATCH = [
    "batch_pred",
    "batch_resid",
    "batch_abs",
    "batch_pred_pct",
    "batch_resid_pct",
    "batch_abs_pct",
]
CAUSAL = [
    "causal_pred",
    "causal_resid",
    "causal_abs",
    "causal_pred_pct",
    "causal_resid_pct",
    "causal_abs_pct",
]


def logit(pctr: pd.Series) -> np.ndarray:
    p = pctr.clip(1e-6, 1 - 1e-6).to_numpy(dtype=np.float64)
    return np.log(p / (1.0 - p))


def attach_ce(frame: pd.DataFrame, npy_path: Path, meta_path: Path) -> pd.DataFrame:
    logits = np.load(npy_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if len(logits) != len(frame):
        raise RuntimeError(f"ce rows {len(logits)} != {len(frame)}")
    if frame["search_id"].iloc[0] != meta["first_search_id"]:
        raise RuntimeError(f"{npy_path.name} is not aligned")
    if frame["search_id"].iloc[-1] != meta["last_search_id"]:
        raise RuntimeError(f"{npy_path.name} tail is not aligned")
    frame = frame.copy()
    frame["ce_logit"] = logits
    return frame


def add_ce_listwise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    grouped = frame.groupby("search_id", sort=False)
    frame["ce_rank"] = grouped["ce_logit"].rank(method="average", ascending=False)
    mean = grouped["ce_logit"].transform("mean")
    std = grouped["ce_logit"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["ce_z"] = (frame["ce_logit"] - mean) / std
    frame["ce_gap"] = grouped["ce_logit"].transform("max") - frame["ce_logit"]
    lo = grouped["ce_logit"].transform("min")
    span = (grouped["ce_logit"].transform("max") - lo).replace(0, np.nan)
    frame["ce_minmax"] = ((frame["ce_logit"] - lo) / span).fillna(0.5)
    return frame


def add_text(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    query = frame["query"].fillna("").astype(str).str.lower()
    title = frame["title"].fillna("").astype(str).str.lower()
    frame["query_len"] = query.str.len()
    frame["title_len"] = title.str.len()
    overlap = []
    for query_tokens, title_tokens in zip(
        query.str.split(), title.str.split(), strict=True
    ):
        query_set, title_set = set(query_tokens), set(title_tokens)
        overlap.append(len(query_set & title_set) / max(len(query_set), 1))
    frame["token_overlap"] = overlap
    query_40 = query.str.slice(0, 40)
    title_40 = title.str.slice(0, 40)
    frame["char_overlap"] = [
        len(set(left) & set(right)) / max(len(set(left) | set(right)), 1)
        for left, right in zip(query_40, title_40, strict=True)
    ]
    return frame


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = add_ce_listwise(frame)
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for column in LOG_COLS:
        frame[column] = np.log1p(frame[column].fillna(0).clip(lower=0))
    if any("pctr" in column for column in AUX):
        raise RuntimeError("auxiliary features must not be built from pctr")
    return add_text(frame)


def encode(
    train: pd.DataFrame, other: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    other = other.copy()
    for column in CATEGORICAL:
        train[column] = train[column].astype("category")
        levels = train[column].cat.categories
        other[column] = pd.Categorical(
            other[column].where(other[column].isin(levels)), categories=levels
        )
    return train, other


def fit_predict(train: pd.DataFrame, other: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    train, other = encode(train, other)
    dataset = lgb.Dataset(
        train[AUX],
        label=y,
        categorical_feature=CATEGORICAL,
        free_raw_data=True,
    )
    model = lgb.train(
        AUX_PARAMS,
        dataset,
        num_boost_round=AUX_ROUNDS,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    return model.predict(other[AUX])


def oof(frame: pd.DataFrame, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    pred = np.empty(len(frame), dtype=np.float64)
    for held in (0, 1):
        train_mask = fold != held
        pred_mask = fold == held
        print(f"aux fold {held} train {int(train_mask.sum())}", flush=True)
        pred[pred_mask] = fit_predict(
            frame.loc[train_mask], frame.loc[pred_mask], y[train_mask]
        )
    return pred


def add_block(frame: pd.DataFrame, pred: np.ndarray, prefix: str) -> None:
    resid = frame["target_logit"].to_numpy() - pred
    frame[f"{prefix}_pred"] = pred
    frame[f"{prefix}_resid"] = resid
    frame[f"{prefix}_abs"] = np.abs(resid)
    grouped = frame.groupby("search_id", sort=False)
    for stem in ("pred", "resid", "abs"):
        column = f"{prefix}_{stem}"
        frame[f"{column}_pct"] = grouped[column].rank(method="average", pct=True)


def attach(keys: pd.DataFrame, table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    merged = keys.merge(
        table[["search_id", "item_id", *columns]],
        on=["search_id", "item_id"],
        how="left",
        validate="m:1",
    )
    if len(merged) != len(keys):
        raise RuntimeError("expected-pctr keys did not match")
    return merged[columns].reset_index(drop=True)


def main() -> None:
    train = load_train(RAW)
    test = load_test(RAW)
    train = attach_ce(train, CE_TRAIN, CE_TRAIN_META)
    test = attach_ce(test, CE_TEST, CE_TEST_META)
    print("row features", flush=True)
    train = prepare(train)
    test = prepare(test)
    train["target_logit"] = logit(train["pctr"])
    test["target_logit"] = logit(test["pctr"])
    train_fold = (
        pd.util.hash_pandas_object(train["search_id"], index=False).to_numpy() % 2
    )
    both = pd.concat([train, test], ignore_index=True)
    both_fold = (
        pd.util.hash_pandas_object(both["search_id"], index=False).to_numpy() % 2
    )
    both_y = both["target_logit"].to_numpy()
    print("batch oof", flush=True)
    batch_pred = oof(both, both_y, both_fold)
    add_block(both, batch_pred, "batch")
    print("causal oof", flush=True)
    causal_pred = np.empty(len(train), dtype=np.float64)
    causal_pred[:] = oof(train, train["target_logit"].to_numpy(), train_fold)
    add_block(train, causal_pred, "causal")
    table = train[["search_id", "item_id", *CAUSAL]].copy()
    batch_train = both.loc[both.index < len(train), ["search_id", "item_id", *BATCH]]
    table = table.merge(
        batch_train, on=["search_id", "item_id"], how="left", validate="1:1"
    )
    del both, train, test
    gc.collect()

    with (EXP25 / "ce_list.pkl").open("rb") as fh:
        base = pickle.load(fh)
    keys = {}
    for split, data in base["splits"].items():
        keys[split] = {
            "train": pd.DataFrame(
                {"search_id": data["train_search_id"], "item_id": data["train_item_id"]}
            ),
            "val": data["val_meta"][["search_id", "item_id"]],
        }
    del base
    gc.collect()
    with (EXP25 / "features.pkl").open("rb") as fh:
        pool = pickle.load(fh)
    pool_columns = pool["ce_list_columns"] + pool["pool_features"]
    out = {
        "pool_columns": pool_columns,
        "batch_features": BATCH,
        "causal_features": CAUSAL,
        "categorical": pool["categorical"],
        "splits": {},
    }
    for split, data in pool["splits"].items():
        out["splits"][split] = {
            "train_X": pd.concat(
                [
                    data["train_X"][pool_columns].reset_index(drop=True),
                    attach(keys[split]["train"], table, BATCH + CAUSAL),
                ],
                axis=1,
            ),
            "val_X": pd.concat(
                [
                    data["val_X"][pool_columns].reset_index(drop=True),
                    attach(keys[split]["val"], table, BATCH + CAUSAL),
                ],
                axis=1,
            ),
            "train_y": data["train_y"],
            "val_y": data["val_y"],
            "val_meta": data["val_meta"],
        }
        print(split, "rows", len(out["splits"][split]["train_X"]), flush=True)
    with (ARTIFACTS / "features.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
