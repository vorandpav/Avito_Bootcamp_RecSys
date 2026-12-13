"""Other impressions of the same item, as a correction to the current pCTR.

Labels are not read. `past` uses only earlier days of train.
`pool` uses every other row in train and test, including the row itself
removed. The ce_list matrix comes from `build_ce_list.py` in this folder.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
CE_LIST = ARTIFACTS / "ce_list.pkl"
RAW = ["search_id", "item_id", "day", "query", "title", "category", "pctr"]
PAST = ["item_past_logit", "item_past_n", "item_past_delta"]
POOL = [
    "item_pool_logit",
    "item_pool_n",
    "item_pool_delta",
    "pair_pool_n",
    "pair_pool_delta",
    "title_pool_logit",
    "title_pool_n",
    "title_pool_delta",
    "pool_vs_list",
]


def logit(pctr: pd.Series) -> pd.Series:
    p = pctr.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def loo(
    frame: pd.DataFrame, keys: list[str], value: str
) -> tuple[pd.Series, pd.Series]:
    grouped = frame.groupby(keys, sort=False)[value]
    total = grouped.transform("sum")
    count = grouped.transform("count")
    others = count - 1
    mean = (total - frame[value]) / others.where(others > 0)
    return mean, others.astype("float64")


def past_item_logit(train: pd.DataFrame) -> pd.DataFrame:
    daily = (
        train.groupby(["item_id", "day"], sort=False)["logit"]
        .agg(day_sum="sum", day_n="count")
        .reset_index()
        .sort_values(["item_id", "day"])
    )
    daily["past_sum"] = (
        daily.groupby("item_id", sort=False)["day_sum"].cumsum() - daily["day_sum"]
    )
    daily["past_n"] = (
        daily.groupby("item_id", sort=False)["day_n"].cumsum() - daily["day_n"]
    )
    out = train.merge(
        daily[["item_id", "day", "past_sum", "past_n"]],
        on=["item_id", "day"],
        how="left",
        validate="many_to_one",
    )
    out["item_past_n"] = out["past_n"].astype("float64")
    out["item_past_logit"] = out["past_sum"] / out["past_n"].where(out["past_n"] > 0)
    out["item_past_delta"] = out["logit"] - out["item_past_logit"]
    return out


def attach(keys: pd.DataFrame, table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    merged = keys.merge(table, on=["search_id", "item_id"], how="left", validate="1:1")
    if len(merged) != len(keys):
        raise RuntimeError("pctr context keys did not match the ce_list matrix")
    return merged[columns].reset_index(drop=True)


def main() -> None:
    if not CE_LIST.exists():
        raise RuntimeError("run build_ce_list.py first")
    train = load_train(RAW)
    test = load_test(RAW)
    train["logit"] = logit(train["pctr"])
    test["logit"] = logit(test["pctr"])
    train = past_item_logit(train)
    both = pd.concat(
        [
            train[["search_id", "item_id", "query", "title", "category", "logit"]],
            test,
        ],
        ignore_index=True,
    )
    both["item_pool_logit"], both["item_pool_n"] = loo(both, ["item_id"], "logit")
    both["item_pool_delta"] = both["logit"] - both["item_pool_logit"]
    pair_logit, both["pair_pool_n"] = loo(both, ["query", "item_id"], "logit")
    both["pair_pool_delta"] = both["logit"] - pair_logit
    title_logit, both["title_pool_n"] = loo(both, ["category", "title"], "logit")
    both["title_pool_logit"] = title_logit
    both["title_pool_delta"] = both["logit"] - title_logit
    train_pool = both.iloc[: len(train)].copy()
    train_pool["search_id"] = train["search_id"].to_numpy()
    list_mean = train_pool.groupby("search_id", sort=False)[
        "item_pool_logit"
    ].transform("mean")
    train_pool["pool_vs_list"] = train_pool["item_pool_logit"] - list_mean
    table = train[["search_id", "item_id", *PAST]].copy()
    for column in POOL:
        table[column] = train_pool[column].to_numpy()

    with CE_LIST.open("rb") as fh:
        base = pickle.load(fh)
    out = {
        "ce_list_columns": base["ce_list_columns"],
        "past_features": PAST,
        "pool_features": POOL,
        "categorical": base["categorical"],
        "splits": {},
    }
    for split, data in base["splits"].items():
        train_keys = pd.DataFrame(
            {
                "search_id": data["train_search_id"],
                "item_id": data["train_item_id"],
            }
        )
        val_keys = data["val_meta"][["search_id", "item_id"]]
        out["splits"][split] = {
            "train_X": pd.concat(
                [
                    data["train_X"].reset_index(drop=True),
                    attach(train_keys, table, PAST + POOL),
                ],
                axis=1,
            ),
            "val_X": pd.concat(
                [
                    data["val_X"].reset_index(drop=True),
                    attach(val_keys, table, PAST + POOL),
                ],
                axis=1,
            ),
            "train_y": data["train_y"],
            "val_y": data["val_y"],
            "val_meta": data["val_meta"],
            "published_iteration": data["published_iteration"],
            "feature_seconds": data["feature_seconds"],
        }
        print(split, "attached", len(out["splits"][split]["train_X"]), flush=True)
    with (ARTIFACTS / "features.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
