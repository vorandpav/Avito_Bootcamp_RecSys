"""Score test with the ce_list model from 00_score.py, days 0-3.

Retrieval vocabulary is fit on days 0-3 only. Day 4 is not added to training.
"""

import json
from pathlib import Path

import features
import lightgbm as lgb

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "model.txt"


def levels_from(model: lgb.Booster) -> dict[str, list]:
    stored = model.pandas_categorical
    return {
        column: [int(value) for value in stored[index]]
        for index, column in enumerate(features.CATEGORICAL)
    }


def main() -> None:
    model = lgb.Booster(model_file=str(MODEL))
    trees = model.num_trees()
    train = load_train(["title", "day"])
    titles = train.loc[train["day"].le(3), "title"]
    print(f"retrieval fit rows {len(titles)}", flush=True)
    fitted = features.fit_retrieval(titles)
    del train, titles
    test_columns = [column for column in features.BASE_COLUMNS if column != "target"]
    test = load_test(test_columns)
    test = features.attach_ce(test, features.CE_TEST)
    print("row features", flush=True)
    test = features.base_transform(test)
    print(f"retrieval apply test {len(test)}", flush=True)
    test = features.assign_retrieval(test, fitted)
    del fitted
    test = features.encode_with_levels(test, levels_from(model))
    scores = model.predict(test[features.COLUMNS], num_iteration=trees)
    out = test[["search_id", "item_id"]].copy()
    out["score"] = scores
    ARTIFACTS.mkdir(exist_ok=True)
    path = ARTIFACTS / "test_predictions.csv"
    out.to_csv(path, index=False)
    summary = {
        "rows": len(out),
        "searches": int(test["search_id"].nunique()),
        "num_iteration": trees,
        "model": MODEL.name,
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "predictions": path.name,
    }
    (ARTIFACTS / "test_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"rows": len(out), "path": path.name}), flush=True)


if __name__ == "__main__":
    main()
