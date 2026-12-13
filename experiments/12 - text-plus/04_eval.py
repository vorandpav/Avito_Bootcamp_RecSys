"""Validation NDCG@10 vs pCTR for splits A and B."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.metric import paired_delta_vs_pctr

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as f:
        train_log = json.load(f)

    rows = []
    for split, data in features["splits"].items():
        model = lgb.Booster(model_file=str(ARTIFACTS / f"model_{split}.txt"))
        scores = model.predict(data["val_X"])
        stats = paired_delta_vs_pctr(data["val_meta"], scores)
        row = {
            "split": split,
            "model_ndcg@10": stats["model_ndcg"],
            "pctr_ndcg@10": stats["pctr_ndcg"],
            "delta_vs_pctr": stats["mean_delta"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            "paired_searches": stats["paired_searches"],
            "best_iteration": train_log["splits"][split]["best_iteration"],
            "training_seconds": train_log["splits"][split]["training_seconds"],
        }
        rows.append(row)
        print(row)

    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    print(f"saved {ROOT / 'metrics.csv'}")

    # free disk: matrices are huge and already evaluated
    (ARTIFACTS / "features.pkl").unlink(missing_ok=True)
    (ARTIFACTS / "extras.pkl").unlink(missing_ok=True)
    print("removed features.pkl and extras.pkl")


if __name__ == "__main__":
    main()
