"""Map target {0,1,3} -> class {0,1,2} for multiclass."""

import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
LABEL_MAP = {0: 0, 1: 1, 3: 2}


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)

    extras = {"splits": {}, "label_mode": "multiclass"}
    for split, data in features["splits"].items():
        data["train_y"] = np.vectorize(LABEL_MAP.get)(data["train_y"])
        data["val_y"] = np.vectorize(LABEL_MAP.get)(data["val_y"])
        extras["splits"][split] = {"train_weight": None, "train_group": None}

    with (ARTIFACTS / "features.pkl").open("wb") as f:
        pickle.dump(features, f)
    with (ARTIFACTS / "extras.pkl").open("wb") as f:
        pickle.dump(extras, f)
    print("updated features labels + extras")


if __name__ == "__main__":
    main()
