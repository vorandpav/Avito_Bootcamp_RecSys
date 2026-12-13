"""Train the union of ablations that beat ce_list on both splits. Then drop the matrices."""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SEED = 2026
NUM_BOOST_ROUND = 3000
EARLY_STOPPING = 100
REPEATS = 2000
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
GROUPS = ("tok_list", "market", "no_location", "item_past")


def paired(model: pd.Series, baseline: pd.Series) -> dict:
    aligned = pd.concat(
        [model.rename("model"), baseline.rename("baseline")],
        axis=1,
        join="inner",
    ).dropna()
    delta = (aligned["model"] - aligned["baseline"]).to_numpy()
    rng = np.random.default_rng(SEED)
    boots = rng.choice(delta, size=(REPEATS, len(delta)), replace=True).mean(axis=1)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {
        "model_ndcg@10": float(aligned["model"].mean()),
        "baseline_ndcg@10": float(aligned["baseline"].mean()),
        "delta": float(delta.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "paired_searches": len(aligned),
    }


def winners(metrics: pd.DataFrame) -> list[str]:
    chosen = []
    for name in GROUPS:
        part = metrics.loc[metrics["variant"].eq(name)]
        if set(part["split"]) == {"A", "B"} and bool((part["ci_low"] > 0).all()):
            chosen.append(name)
    return chosen


def combo_columns(features: dict, chosen: list[str]) -> tuple[list[str], list[str]]:
    columns = list(features["ce_list_columns"])
    if "no_location" in chosen:
        columns = [column for column in columns if column != "location_id"]
    extra = {
        "tok_list": features["tok_features"],
        "market": features["market_features"],
        "item_past": features["past_features"],
    }
    for name in chosen:
        columns.extend(extra.get(name, []))
    categorical = ["category"] if "no_location" in chosen else features["categorical"]
    return columns, categorical


def main() -> None:
    metrics = pd.read_csv(ROOT / "metrics.csv")
    chosen = winners(metrics)
    print("winners", chosen, flush=True)
    if len(chosen) < 2:
        print("combo skipped: fewer than two groups beat ce_list on both splits")
    else:
        with (ARTIFACTS / "features.pkl").open("rb") as fh:
            features = pickle.load(fh)
        with (ARTIFACTS / "extras.pkl").open("rb") as fh:
            extras = pickle.load(fh)
        with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as fh:
            train_log = json.load(fh)
        columns, categorical = combo_columns(features, chosen)
        name = "combo"
        train_log["variants"][name] = {
            "columns": columns,
            "categorical": categorical,
            "from": chosen,
            "splits": {},
        }
        per_control = {}
        for split, data in features["splits"].items():
            control_spec = train_log["variants"]["ce_list"]
            control = lgb.Booster(
                model_file=str(ARTIFACTS / control_spec["splits"][split]["model_path"])
            )
            control_scores = control.predict(
                data["val_X"][control_spec["columns"]],
                num_iteration=control_spec["splits"][split]["best_iteration"],
            )
            per_control[split] = ndcg_at_10_per_search(data["val_meta"], control_scores)
            extra = extras["splits"][split]
            train_set = lgb.Dataset(
                data["train_X"][columns],
                label=data["train_y"],
                weight=extra["train_weight"],
                group=extra["train_group"],
                categorical_feature=categorical,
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
            train_log["variants"][name]["splits"][split] = {
                "best_iteration": model.best_iteration,
                "training_seconds": elapsed,
                "model_path": model_path.name,
            }
            scores = model.predict(
                data["val_X"][columns], num_iteration=model.best_iteration
            )
            stats = paired(
                ndcg_at_10_per_search(data["val_meta"], scores), per_control[split]
            )
            row = {
                "variant": name,
                "split": split,
                "model_ndcg@10": stats["model_ndcg@10"],
                "ce_list_ndcg@10": stats["baseline_ndcg@10"],
                "delta_vs_ce_list": stats["delta"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "ndcg_25": np.nan,
                "delta_vs_25": np.nan,
                "ci25_low": np.nan,
                "ci25_high": np.nan,
                "paired_searches": stats["paired_searches"],
                "best_iteration": model.best_iteration,
                "training_seconds": elapsed,
                "published_ndcg": data["published_ndcg"],
                "bootstrap_repeats": REPEATS,
                "combo_from": "+".join(chosen),
            }
            metrics = pd.concat([metrics, pd.DataFrame([row])], ignore_index=True)
            print(row, flush=True)
        with (ARTIFACTS / "train_log.json").open("w", encoding="utf-8") as fh:
            json.dump(train_log, fh, indent=2)
        metrics.to_csv(ROOT / "metrics.csv", index=False)

    (ARTIFACTS / "features.pkl").unlink(missing_ok=True)
    (ARTIFACTS / "extras.pkl").unlink(missing_ok=True)
    print("removed features.pkl and extras.pkl")


if __name__ == "__main__":
    main()
