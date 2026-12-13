"""Fit the frozen tree count on every labeled day, then score test.

Days 0–4 are the training rows. Day 4 does not choose the number of trees:
that count is read from day4.json. Retrieval vocabulary is fit on these same
days, not on test.
"""

import json
from pathlib import Path
from time import perf_counter

import features
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    day4 = json.loads((ARTIFACTS / "day4.json").read_text(encoding="utf-8"))
    rounds = int(day4["best_iteration"])
    train, test = features.load_raw()
    print("pool", flush=True)
    train, test = features.add_pool(train, test)
    print("neighbor", flush=True)
    train, test = features.add_neighbor(train, test)
    train = features.attach_ce(train, features.CE_TRAIN)
    test = features.attach_ce(test, features.CE_TEST)
    print("row features", flush=True)
    train = features.base_transform(train)
    test = features.base_transform(test)
    print(f"fit rows {len(train)} test rows {len(test)} trees {rounds}", flush=True)
    train, test = features.retrieval_and_categories(train, test)
    columns = features.COLUMNS
    train_set = lgb.Dataset(
        train[columns],
        label=train["target"].to_numpy(),
        categorical_feature=features.CATEGORICAL,
        free_raw_data=True,
    )
    started = perf_counter()
    model = lgb.train(
        features.PARAMS,
        train_set,
        num_boost_round=rounds,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    seconds = perf_counter() - started
    scores = model.predict(test[columns])
    ARTIFACTS.mkdir(exist_ok=True)
    model.save_model(str(ARTIFACTS / "model.txt"))
    out = test[["search_id", "item_id"]].copy()
    out["score"] = scores
    path = ARTIFACTS / "test_predictions.csv"
    out.to_csv(path, index=False)
    log = {
        "train_rows": len(train),
        "train_days": sorted(features.LABELED_DAYS),
        "trees": rounds,
        "day4_ndcg": day4["ndcg"],
        "day4_trees": day4["best_iteration"],
        "training_seconds": seconds,
        "test_rows": len(out),
        "test_searches": int(test["search_id"].nunique()),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "columns": columns,
        "predictions": path.name,
        "model": "model.txt",
    }
    (ARTIFACTS / "train_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(
        json.dumps({"rows": len(out), "trees": rounds, "seconds": seconds}), flush=True
    )


if __name__ == "__main__":
    main()
