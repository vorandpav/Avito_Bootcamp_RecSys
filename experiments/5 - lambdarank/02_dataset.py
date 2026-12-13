"""LambdaRank: labels 0/1/2, contiguous groups by search_id (rewrites features.pkl)."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
LABEL_MAP = {0: 0, 1: 1, 3: 2}


def group_sizes(search_ids: np.ndarray) -> np.ndarray:
    return pd.Series(search_ids).groupby(search_ids, sort=False).size().to_numpy()


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)

    extras = {"splits": {}}
    for split, data in features["splits"].items():
        order = np.argsort(data["train_search_id"], kind="stable")
        data["train_X"] = data["train_X"].iloc[order].reset_index(drop=True)
        data["train_y"] = np.vectorize(LABEL_MAP.get)(data["train_y"][order])
        data["train_search_id"] = data["train_search_id"][order]
        extras["splits"][split] = {
            "train_weight": None,
            "train_group": group_sizes(data["train_search_id"]),
        }

    with (ARTIFACTS / "features.pkl").open("wb") as f:
        pickle.dump(features, f)
    with (ARTIFACTS / "extras.pkl").open("wb") as f:
        pickle.dump(extras, f)
    print("updated features.pkl + extras.pkl")


if __name__ == "__main__":
    main()
