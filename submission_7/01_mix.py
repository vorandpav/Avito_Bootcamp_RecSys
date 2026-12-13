"""Listwise z-mix 0.7 neighbor (3) + 0.3 pool (2). Action labels are not read."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
KEYS = ["search_id", "item_id"]
LEFT_W = 0.7


def list_z(search_id: pd.Series, scores: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"search_id": search_id.to_numpy(), "score": scores})
    grouped = frame.groupby("search_id", sort=False)["score"]
    std = grouped.transform("std").fillna(1.0).replace(0, 1.0)
    return ((frame["score"] - grouped.transform("mean")) / std).to_numpy()


def load_scores(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={name: "string" for name in KEYS},
        keep_default_na=False,
    )
    frame["score"] = pd.to_numeric(frame["score"]).to_numpy(dtype=float)
    return frame


def main() -> None:
    left = load_scores(ARTIFACTS / "neighbor.csv")
    right = load_scores(ARTIFACTS / "pool.csv")
    mixed = list_z(left["search_id"], left["score"].to_numpy()) * LEFT_W
    mixed += list_z(right["search_id"], right["score"].to_numpy()) * (1.0 - LEFT_W)
    out = left[KEYS].copy()
    out["score"] = mixed
    path = ARTIFACTS / "test_predictions.csv"
    out.to_csv(path, index=False)
    report = {
        "rows": len(out),
        "searches": int(out["search_id"].nunique()),
        "left": "neighbor.csv",
        "right": "pool.csv",
        "weight_left": LEFT_W,
        "score_mean": float(mixed.mean()),
        "score_std": float(mixed.std()),
    }
    (ARTIFACTS / "mix.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
