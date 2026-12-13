"""LightGBM LambdaRank with early stopping."""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SEED = 2026
NUM_BOOST_ROUND = 1000
EARLY_STOPPING = 50
LABEL_MAP = {0: 0, 1: 1, 3: 2}
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def group_sizes(search_ids: np.ndarray) -> np.ndarray:
    return pd.Series(search_ids).groupby(search_ids, sort=False).size().to_numpy()


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "extras.pkl").open("rb") as f:
        extras = pickle.load(f)

    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "splits": {},
    }
    for split, data in features["splits"].items():
        extra = extras["splits"][split]
        train_set = lgb.Dataset(
            data["train_X"],
            label=data["train_y"],
            group=extra["train_group"],
            categorical_feature=features["categorical"],
            free_raw_data=False,
        )
        val_ids = data["val_meta"]["search_id"].to_numpy()
        val_order = np.argsort(val_ids, kind="stable")
        val_X = data["val_X"].iloc[val_order].reset_index(drop=True)
        val_y = np.vectorize(LABEL_MAP.get)(data["val_y"][val_order])
        val_set = lgb.Dataset(
            val_X,
            label=val_y,
            group=group_sizes(val_ids[val_order]),
            reference=train_set,
            free_raw_data=False,
        )
        start = perf_counter()
        model = lgb.train(
            PARAMS,
            train_set,
            num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[val_set],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        elapsed = perf_counter() - start
        model_path = ARTIFACTS / f"model_{split}.txt"
        model.save_model(str(model_path))
        log["splits"][split] = {
            "best_iteration": model.best_iteration,
            "training_seconds": elapsed,
            "model_path": model_path.name,
        }
        print(split, log["splits"][split])

    with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
