"""Two binary heads on the exp25 all-three features.

P(action) is fit on every row. P(contact | action) is fit only on rows with
target > 0 and is regularized: few contacts exist. The ranking score is
P(action) * (1 + 2 * P(contact | action)).
"""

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
ACTION_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}
CONTACT_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "lambda_l2": 5.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def _train(params, train_X, train_y, val_X, val_y, categorical):
    train_set = lgb.Dataset(
        train_X,
        label=train_y,
        categorical_feature=categorical,
        free_raw_data=False,
    )
    val_set = lgb.Dataset(val_X, label=val_y, reference=train_set, free_raw_data=False)
    model = lgb.train(
        params,
        train_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    return model


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)

    columns = features["base_features"] + features["extra_features"]
    categorical = features["categorical"]
    log = {
        "action_params": ACTION_PARAMS,
        "contact_params": CONTACT_PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "columns": columns,
        "splits": {},
    }
    for split, data in features["splits"].items():
        train_X = data["train_X"][columns]
        val_X = data["val_X"][columns]
        train_y = np.asarray(data["train_y"])
        val_y = np.asarray(data["val_y"])
        started = perf_counter()
        action = _train(
            ACTION_PARAMS,
            train_X,
            (train_y > 0).astype(np.float32),
            val_X,
            (val_y > 0).astype(np.float32),
            categorical,
        )
        contact_train = train_y > 0
        contact_val = val_y > 0
        contact = _train(
            CONTACT_PARAMS,
            train_X.iloc[contact_train],
            (train_y[contact_train] == 3).astype(np.float32),
            val_X.iloc[contact_val],
            (val_y[contact_val] == 3).astype(np.float32),
            categorical,
        )
        seconds = perf_counter() - started
        action.save_model(str(ARTIFACTS / f"model_{split}_action.txt"))
        contact.save_model(str(ARTIFACTS / f"model_{split}_contact.txt"))
        log["splits"][split] = {
            "action_best_iteration": int(action.best_iteration),
            "contact_best_iteration": int(contact.best_iteration),
            "training_seconds": seconds,
            "train_actions": int(contact_train.sum()),
            "train_contacts": int((train_y == 3).sum()),
            "val_actions": int(contact_val.sum()),
            "val_contacts": int((val_y == 3).sum()),
        }
        print(f"{split}: {log['splits'][split]}", flush=True)

    (ARTIFACTS / "train_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
