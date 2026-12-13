"""LightGBM regression, fixed 300 rounds, no early stopping."""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SEED = 2026
NUM_BOOST_ROUND = 300
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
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

    log = {"params": PARAMS, "num_boost_round": NUM_BOOST_ROUND, "splits": {}}
    for split, data in features["splits"].items():
        extra = extras["splits"][split]
        train_set = lgb.Dataset(
            data["train_X"],
            label=data["train_y"],
            weight=extra["train_weight"],
            group=extra["train_group"],
            categorical_feature=features["categorical"],
            free_raw_data=False,
        )
        start = perf_counter()
        model = lgb.train(PARAMS, train_set, num_boost_round=NUM_BOOST_ROUND)
        elapsed = perf_counter() - start
        model_path = ARTIFACTS / f"model_{split}.txt"
        model.save_model(str(model_path))
        log["splits"][split] = {
            "best_iteration": model.current_iteration(),
            "training_seconds": elapsed,
            "model_path": model_path.name,
        }
        print(split, log["splits"][split])

    with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
