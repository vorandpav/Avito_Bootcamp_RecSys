"""ce_list regression, plus one ablation at a time. Same hyperparameters as experiment 20."""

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


def variants(features: dict) -> dict[str, dict]:
    base = features["ce_list_columns"]
    both = features["categorical"]
    category_only = ["category"]
    return {
        "ce_list": {"columns": base, "categorical": both},
        "tok_list": {
            "columns": base + features["tok_features"],
            "categorical": both,
        },
        "market": {
            "columns": base + features["market_features"],
            "categorical": both,
        },
        "no_location": {
            "columns": [column for column in base if column != "location_id"],
            "categorical": category_only,
        },
        "item_past": {
            "columns": base + features["past_features"],
            "categorical": both,
        },
    }


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)
    with (ARTIFACTS / "extras.pkl").open("rb") as fh:
        extras = pickle.load(fh)

    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "seed": SEED,
        "variants": {},
    }
    for name, spec in variants(features).items():
        columns = spec["columns"]
        log["variants"][name] = {
            "columns": columns,
            "categorical": spec["categorical"],
            "splits": {},
        }
        for split, data in features["splits"].items():
            extra = extras["splits"][split]
            train_set = lgb.Dataset(
                data["train_X"][columns],
                label=data["train_y"],
                weight=extra["train_weight"],
                group=extra["train_group"],
                categorical_feature=spec["categorical"],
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
            model_path = ARTIFACTS / f"model_{split}_{name}.txt"
            model.save_model(str(model_path))
            log["variants"][name]["splits"][split] = {
                "best_iteration": model.best_iteration,
                "training_seconds": elapsed,
                "model_path": model_path.name,
            }
            print(name, split, log["variants"][name]["splits"][split], flush=True)

    with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
