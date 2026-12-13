"""Pool, the closest neighbor, and both overlap blocks together."""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SEED = 2026
NUM_BOOST_ROUND = 3000
EARLY_STOPPING = 100
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)
    variants = {
        "pool": features["pool_columns"],
        "neighbor": features["pool_columns"] + features["neighbor_features"],
        "stack": features["pool_columns"]
        + features["neighbor_features"]
        + features["mean_features"],
    }
    categorical = features["categorical"]
    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "seed": SEED,
        "variants": {},
    }
    for variant, columns in variants.items():
        log["variants"][variant] = {"columns": columns, "splits": {}}
        for split, data in features["splits"].items():
            train_set = lgb.Dataset(
                data["train_X"][columns],
                label=data["train_y"],
                categorical_feature=categorical,
                free_raw_data=False,
            )
            val_set = lgb.Dataset(
                data["val_X"][columns],
                label=data["val_y"],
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
            path = ARTIFACTS / f"model_{split}_{variant}.txt"
            model.save_model(str(path))
            log["variants"][variant]["splits"][split] = {
                "best_iteration": model.best_iteration,
                "training_seconds": elapsed,
                "model_path": path.name,
            }
            print(variant, split, log["variants"][variant]["splits"][split], flush=True)
    with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
