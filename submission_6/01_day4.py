"""Choose the number of trees: train on days 0–3, early stop on day 4.

Day 4 is not used again when the submitted model is fit.
"""

import json
from pathlib import Path
from time import perf_counter

import features
import lightgbm as lgb

from src.metric import ndcg_at_10

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def fit_early_stop(train, val):
    columns = features.COLUMNS
    train_set = lgb.Dataset(
        train[columns],
        label=train["target"].to_numpy(),
        categorical_feature=features.CATEGORICAL,
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        val[columns],
        label=val["target"].to_numpy(),
        reference=train_set,
        free_raw_data=False,
    )
    started = perf_counter()
    model = lgb.train(
        features.PARAMS,
        train_set,
        num_boost_round=features.NUM_BOOST_ROUND,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(features.EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    return model, perf_counter() - started


def main() -> None:
    train, test = features.load_raw()
    print("pool", flush=True)
    train, test = features.add_pool(train, test)
    print("neighbor", flush=True)
    train, test = features.add_neighbor(train, test)
    del test
    train = features.attach_ce(train, features.CE_TRAIN)
    print("row features", flush=True)
    train = features.base_transform(train)
    fit_rows = train.loc[train["day"].le(3)].copy()
    val_rows = train.loc[train["day"].eq(4)].copy()
    del train
    print(f"split rows {len(fit_rows)} {len(val_rows)}", flush=True)
    fit_rows, val_rows = features.retrieval_and_categories(fit_rows, val_rows)
    model, seconds = fit_early_stop(fit_rows, val_rows)
    rounds = int(model.best_iteration)
    scores = model.predict(val_rows[features.COLUMNS], num_iteration=rounds)
    score = ndcg_at_10(val_rows, scores)
    pctr = ndcg_at_10(val_rows, val_rows["pctr"].to_numpy())
    ARTIFACTS.mkdir(exist_ok=True)
    model.save_model(str(ARTIFACTS / "model_day4.txt"))
    report = {
        "ndcg": score,
        "pctr_ndcg": pctr,
        "best_iteration": rounds,
        "training_seconds": seconds,
        "train_rows": len(fit_rows),
        "val_rows": len(val_rows),
        "val_searches": int(val_rows["search_id"].nunique()),
        "columns": features.COLUMNS,
    }
    (ARTIFACTS / "day4.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ndcg": score, "trees": rounds}), flush=True)


if __name__ == "__main__":
    main()
