"""Same regression as experiment 20. Control uses the zero-shot logit; sft uses the tuned one."""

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
    specs = {
        "ce_list": features["ce_list_columns"],
        "sft": features["sft_columns"],
    }
    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "seed": SEED,
        "variants": {},
    }
    for name, columns in specs.items():
        log["variants"][name] = {"columns": columns, "splits": {}}
        for split, data in features["splits"].items():
            train_set = lgb.Dataset(
                data["train_X"][columns],
                label=data["train_y"],
                categorical_feature=features["categorical"],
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
