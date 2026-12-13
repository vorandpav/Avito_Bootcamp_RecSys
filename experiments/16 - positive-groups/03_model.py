"""Exp25 all-three features. Train only on searches that contain a positive target."""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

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

    columns = features["base_features"] + features["extra_features"]
    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "columns": columns,
        "splits": {},
    }
    for split, data in features["splits"].items():
        extra = extras["splits"][split]
        search_id = np.asarray(data["train_search_id"])
        y = np.asarray(data["train_y"])
        positive = set(search_id[y > 0].tolist())
        mask = np.fromiter(
            (sid in positive for sid in search_id),
            dtype=bool,
            count=len(search_id),
        )
        train_X = data["train_X"].iloc[mask]
        train_y = y[mask]
        weight = extra["train_weight"]
        if weight is not None:
            weight = np.asarray(weight)[mask]
        train_set = lgb.Dataset(
            train_X[columns],
            label=train_y,
            weight=weight,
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
            "train_rows": int(mask.sum()),
            "train_rows_before": len(mask),
            "positive_searches": len(positive),
        }
        print(
            f"{split}: rows {int(mask.sum())}/{len(mask)} "
            f"searches {len(positive)} best_iteration={model.best_iteration} "
            f"seconds={seconds:.1f}",
            flush=True,
        )

    (ARTIFACTS / "train_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
