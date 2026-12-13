"""Exp25 all-three features plus prior-day history. Same regression settings."""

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
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "extras.pkl").open("rb") as f:
        extras = pickle.load(f)

    columns = features["features"]
    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "columns": columns,
        "splits": {},
    }
    for split, data in features["splits"].items():
        extra = extras["splits"][split]
        train_set = lgb.Dataset(
            data["train_X"][columns],
            label=data["train_y"],
            weight=extra["train_weight"],
            categorical_feature=features["categorical"],
            free_raw_data=False,
        )
        val_set = lgb.Dataset(
            data["val_X"][columns],
            label=data["val_y"],
            reference=train_set,
            free_raw_data=False,
        )
        started = perf_counter()
        model = lgb.train(
            PARAMS,
            train_set,
            num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[val_set],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        seconds = perf_counter() - started
        model.save_model(str(ARTIFACTS / f"model_{split}.txt"))
        log["splits"][split] = {
            "best_iteration": int(model.best_iteration),
            "training_seconds": seconds,
        }
        print(
            f"{split}: best_iteration={model.best_iteration} seconds={seconds:.1f}",
            flush=True,
        )

    (ARTIFACTS / "train_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
