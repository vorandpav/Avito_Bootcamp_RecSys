"""Validation rows for a zero-shot cross-encoder on top of experiment 14.

Keeps every item of a search that has at least one positive target.
Rank follows the experiment 14 score, with the same item_id tie break as NDCG.
"""

import pickle
from pathlib import Path

import pandas as pd

from src.data import ID_DTYPES, SPLIT_DAYS, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
REF = ROOT.parent / "14 - sparse-text" / "artifacts" / "predictions"
COLUMNS = ["search_id", "item_id", "query", "title", "target", "day", "pctr"]


def _ranked(val: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    merged = val.merge(scores, on=["search_id", "item_id"], how="left", validate="1:1")
    if merged["score"].isna().any():
        raise RuntimeError("experiment 14 predictions do not cover this validation day")
    positive = merged.loc[merged["target"] > 0, "search_id"].drop_duplicates()
    merged = merged.loc[merged["search_id"].isin(positive)].copy()
    merged = merged.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    merged["rank"] = merged.groupby("search_id", sort=False).cumcount()
    merged["query"] = merged["query"].fillna("").astype(str)
    merged["title"] = merged["title"].fillna("").astype(str)
    return merged.reset_index(drop=True)


def main() -> None:
    frame = load_train(COLUMNS)
    out = {}
    for split, (_, val_days) in SPLIT_DAYS.items():
        day = frame.loc[frame["day"].isin(val_days), COLUMNS]
        scores = pd.read_csv(REF / f"{split}_all.csv", dtype=ID_DTYPES)
        ranked = _ranked(day, scores)
        out[split] = ranked
        print(
            f"{split}: rows {len(ranked)} searches {ranked['search_id'].nunique()} "
            f"max_rank {int(ranked['rank'].max())}",
            flush=True,
        )
    with (ARTIFACTS / "candidates.pkl").open("wb") as f:
        pickle.dump(out, f)
    print(f"saved {ARTIFACTS / 'candidates.pkl'}")


if __name__ == "__main__":
    main()
