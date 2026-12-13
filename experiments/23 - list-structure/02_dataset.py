"""Plain labels, no sample weights, no ranking groups."""

import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)

    extras = {"splits": {}}
    for split in features["splits"]:
        extras["splits"][split] = {
            "train_weight": None,
            "train_group": None,
        }
    with (ARTIFACTS / "extras.pkl").open("wb") as fh:
        pickle.dump(extras, fh)
    print(f"saved {ARTIFACTS / 'extras.pkl'}")


if __name__ == "__main__":
    main()
