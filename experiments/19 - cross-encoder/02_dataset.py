"""How much of the ideal gain already sits inside the baseline top-50.

This is the ceiling for any reranker that is not allowed to look past rank 50.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.metric import ndcg_at_10

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
TOP_K = 50
DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def _search_stats(group: pd.DataFrame) -> dict[str, float]:
    gains = group["target"].to_numpy(dtype=float)
    ideal = np.sort(gains)[::-1][:10]
    idcg = float(np.dot(ideal, DISCOUNTS[: len(ideal)]))
    inside = group["rank"].to_numpy() < TOP_K
    available = np.sort(gains[inside])[::-1][:10]
    ceiling = float(np.dot(available, DISCOUNTS[: len(available)])) / idcg
    total_gain = float(gains.sum())
    return {
        "ceiling": ceiling,
        "list_size": float(len(group)),
        "positive_in": float(((gains > 0) & inside).sum()),
        "positive_all": float((gains > 0).sum()),
        "contact_in": float(((gains == 3) & inside).sum()),
        "contact_all": float((gains == 3).sum()),
        "gain_in": float(gains[inside].sum()),
        "gain_all": total_gain,
    }


def _summarize(frame: pd.DataFrame) -> dict[str, float | int]:
    rows = [_search_stats(group) for _, group in frame.groupby("search_id", sort=False)]
    stats = pd.DataFrame(rows)
    contact = frame.groupby("search_id")["target"].transform("max").eq(3)
    summary = {
        "positive_searches": int(frame["search_id"].nunique()),
        "rows": len(frame),
        "top50_pairs": int((frame["rank"] < TOP_K).sum()),
        "searches_longer_than_50": int((stats["list_size"] > TOP_K).sum()),
        "mean_list_size": float(stats["list_size"].mean()),
        "positive_items_in_top50": float(
            stats["positive_in"].sum() / stats["positive_all"].sum()
        ),
        "gain_in_top50": float(stats["gain_in"].sum() / stats["gain_all"].sum()),
        "baseline_ndcg": float(ndcg_at_10(frame, frame["score"].to_numpy())),
        "ceiling_ndcg": float(stats["ceiling"].mean()),
        "contact_searches": int(frame.loc[contact, "search_id"].nunique()),
    }
    if stats["contact_all"].sum() > 0:
        summary["contact_items_in_top50"] = float(
            stats["contact_in"].sum() / stats["contact_all"].sum()
        )
    contact_frame = frame.loc[contact]
    if not contact_frame.empty:
        contact_rows = [
            _search_stats(group)
            for _, group in contact_frame.groupby("search_id", sort=False)
        ]
        summary["contact_ceiling_ndcg"] = float(
            pd.DataFrame(contact_rows)["ceiling"].mean()
        )
        summary["contact_baseline_ndcg"] = float(
            ndcg_at_10(contact_frame, contact_frame["score"].to_numpy())
        )
    return summary


def main() -> None:
    with (ARTIFACTS / "candidates.pkl").open("rb") as f:
        candidates = pickle.load(f)
    coverage = {split: _summarize(frame) for split, frame in candidates.items()}
    for split, summary in coverage.items():
        print(split, summary, flush=True)
    (ARTIFACTS / "coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'coverage.json'}")


if __name__ == "__main__":
    main()
