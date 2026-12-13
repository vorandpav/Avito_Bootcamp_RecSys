"""Exp25 all-three stack, with the cross-encoder logit and list context as ablations."""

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
RETRIEVAL = ["word_tfidf", "bm25", "char_tfidf"]
CE = ["ce_logit"]
CE_LIST = ["ce_logit", "ce_rank", "ce_z", "ce_gap", "ce_minmax"]
CONTEXT = [
    "bm25_rank",
    "bm25_z",
    "bm25_gap",
    "bm25_cat_rank",
    "bm25_cat_gap",
    "pctr_vs_best_bm25",
]
VARIANTS = {
    "all": RETRIEVAL,
    "ce": RETRIEVAL + CE,
    "ce_list": RETRIEVAL + CE_LIST,
    "context": RETRIEVAL + CONTEXT,
    "ce_context": RETRIEVAL + CE_LIST + CONTEXT,
}


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "extras.pkl").open("rb") as f:
        extras = pickle.load(f)

    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "early_stopping": EARLY_STOPPING,
        "seed": SEED,
        "variants": {},
    }
    for variant, extra_cols in VARIANTS.items():
        columns = features["base_features"] + extra_cols
        log["variants"][variant] = {"columns": columns, "splits": {}}
        for split, data in features["splits"].items():
            extra = extras["splits"][split]
            train_set = lgb.Dataset(
                data["train_X"][columns],
                label=data["train_y"],
                weight=extra["train_weight"],
                group=extra["train_group"],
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
            model_path = ARTIFACTS / f"model_{split}_{variant}.txt"
            model.save_model(str(model_path))
            log["variants"][variant]["splits"][split] = {
                "best_iteration": model.best_iteration,
                "training_seconds": elapsed,
                "model_path": model_path.name,
            }
            print(variant, split, log["variants"][variant]["splits"][split], flush=True)

    with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
