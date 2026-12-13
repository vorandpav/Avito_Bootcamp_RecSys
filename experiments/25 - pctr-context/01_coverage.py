"""How often the same item, query or title shows up again.

No model. Answers whether a pCTR taken from other impressions
has anything to attach to, before we spend a training run on it.
"""

import json
from pathlib import Path

import pandas as pd

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
COLUMNS = ["search_id", "item_id", "day", "query", "title", "category"]


def repeat_flag(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    return frame.groupby(keys, sort=False)["item_id"].transform("size").gt(1)


def past_flag(frame: pd.DataFrame, key: str) -> pd.Series:
    daily = (
        frame.groupby([key, "day"], sort=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values([key, "day"])
    )
    daily["before"] = daily.groupby(key, sort=False)["n"].cumsum() - daily["n"]
    merged = frame.merge(daily[[key, "day", "before"]], on=[key, "day"], how="left")
    return merged["before"].gt(0).reset_index(drop=True)


def main() -> None:
    train = load_train(COLUMNS)
    test = load_test(COLUMNS)
    both = pd.concat([train, test], ignore_index=True)
    train = train.reset_index(drop=True)
    flags = pd.DataFrame(
        {
            "day": train["day"].to_numpy(),
            "item_past": past_flag(train, "item_id").to_numpy(),
            "item_same_day": train.groupby(["day", "item_id"], sort=False)["item_id"]
            .transform("size")
            .gt(1)
            .to_numpy(),
            "item_in_train": repeat_flag(train, ["item_id"]).to_numpy(),
            "item_in_train_test": repeat_flag(both, ["item_id"])
            .iloc[: len(train)]
            .to_numpy(),
            "query_item_in_train_test": repeat_flag(both, ["query", "item_id"])
            .iloc[: len(train)]
            .to_numpy(),
            "title_in_category": repeat_flag(both, ["category", "title"])
            .iloc[: len(train)]
            .to_numpy(),
        }
    )
    rows = []
    for day, part in flags.groupby("day", sort=True):
        rows.append(
            {
                "slice": f"day_{int(day)}",
                "rows": len(part),
                **{
                    col: float(part[col].mean()) for col in part.columns if col != "day"
                },
            }
        )
    test_flags = pd.DataFrame(
        {
            "item_same_day": test.groupby(["day", "item_id"], sort=False)["item_id"]
            .transform("size")
            .gt(1)
            .to_numpy(),
            "item_in_train_test": repeat_flag(both, ["item_id"])
            .iloc[len(train) :]
            .to_numpy(),
            "query_item_in_train_test": repeat_flag(both, ["query", "item_id"])
            .iloc[len(train) :]
            .to_numpy(),
            "title_in_category": repeat_flag(both, ["category", "title"])
            .iloc[len(train) :]
            .to_numpy(),
            "item_seen_in_train": test["item_id"]
            .isin(set(train["item_id"]))
            .to_numpy(),
        }
    )
    rows.append(
        {
            "slice": "test",
            "rows": len(test),
            **{col: float(test_flags[col].mean()) for col in test_flags.columns},
        }
    )
    table = pd.DataFrame(rows)
    train["pool_repeat"] = flags["item_in_train_test"].to_numpy()
    search_share = train.groupby("search_id", sort=False)["pool_repeat"].mean()
    summary = {
        "searches": int(search_share.size),
        "searches_repeat_ge_15": float(search_share.ge(0.15).mean()),
        "searches_repeat_ge_50": float(search_share.ge(0.50).mean()),
    }
    table.to_csv(ARTIFACTS / "coverage.csv", index=False)
    (ARTIFACTS / "coverage.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(table.to_string(index=False), flush=True)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
