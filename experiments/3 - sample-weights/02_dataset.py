"""Sample weights: no-action=1, click=1, contact=3."""

import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)

    extras = {"splits": {}}
    for split, data in features["splits"].items():
        y = data["train_y"]
        extras["splits"][split] = {
            "train_weight": np.where(y == 0, 1.0, y.astype(float)),
            "train_group": None,
        }
    with (ARTIFACTS / "extras.pkl").open("wb") as f:
        pickle.dump(extras, f)
    print(f"saved {ARTIFACTS / 'extras.pkl'}")


if __name__ == "__main__":
    main()
