"""Score the ce_list model from 00_score.py on day 4.

The tree was fit on days 0-3. Day 4 is not used for training.
Test is scored by 02_test.py.
"""

import json
from pathlib import Path

import features
import lightgbm as lgb

from src.metric import ndcg_at_10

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
    train, test = features.load_raw()
    del test
    train = features.attach_ce(train, features.CE_TRAIN)
    print("row features", flush=True)
    train = features.base_transform(train)
    fit_rows = train.loc[train["day"].le(3)].copy()
    val_rows = train.loc[train["day"].eq(4)].copy()
    del train
    print(f"split rows {len(fit_rows)} {len(val_rows)}", flush=True)
    fitted = features.fit_retrieval(fit_rows["title"])
    del fit_rows
    print(f"retrieval apply val {len(val_rows)}", flush=True)
    val_rows = features.assign_retrieval(val_rows, fitted)
    del fitted
    val_rows = features.encode_with_levels(val_rows, levels_from(model))
    scores = model.predict(val_rows[features.COLUMNS], num_iteration=trees)
    score = ndcg_at_10(val_rows, scores)
    ARTIFACTS.mkdir(exist_ok=True)
    report = {
        "ndcg": score,
        "num_iteration": trees,
        "val_rows": len(val_rows),
        "val_searches": int(val_rows["search_id"].nunique()),
        "columns": features.COLUMNS,
        "model": MODEL.name,
    }
    (ARTIFACTS / "day4.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ndcg": score, "trees": trees}), flush=True)


if __name__ == "__main__":
    main()
