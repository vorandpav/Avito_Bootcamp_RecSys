"""NDCG of the overlap stack against the pool and against the neighbor."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search, paired_delta_vs_pctr

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPEATS = 2000
SEED = 2026


def paired(frame: pd.DataFrame, scores: np.ndarray, baseline: np.ndarray) -> dict:
    model = ndcg_at_10_per_search(frame, scores)
    base = ndcg_at_10_per_search(frame, baseline)
    aligned = pd.concat(
        [model.rename("model"), base.rename("baseline")], axis=1, join="inner"
    ).dropna()
    delta = (aligned["model"] - aligned["baseline"]).to_numpy()
    rng = np.random.default_rng(SEED)
    boots = rng.choice(delta, size=(REPEATS, len(delta)), replace=True).mean(axis=1)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_delta": float(delta.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as fh:
        train_log = json.load(fh)
    rows = []
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        saved = {}
        for variant, spec in train_log["variants"].items():
            model = lgb.Booster(
                model_file=str(ARTIFACTS / f"model_{split}_{variant}.txt")
            )
            saved[variant] = model.predict(
                data["val_X"][spec["columns"]],
                num_iteration=spec["splits"][split]["best_iteration"],
            )
        for variant, scores in saved.items():
            vs_pctr = paired_delta_vs_pctr(meta, scores, seed=SEED, repeats=REPEATS)
            vs_pool = paired(meta, scores, saved["pool"])
            vs_neighbor = paired(meta, scores, saved["neighbor"])
            split_log = train_log["variants"][variant]["splits"][split]
            row = {
                "variant": variant,
                "split": split,
                "model_ndcg@10": vs_pctr["model_ndcg"],
                "pctr_ndcg@10": vs_pctr["pctr_ndcg"],
                "delta_vs_pctr": vs_pctr["mean_delta"],
                "pctr_ci_low": vs_pctr["ci_low"],
                "pctr_ci_high": vs_pctr["ci_high"],
                "delta_vs_pool": vs_pool["mean_delta"],
                "pool_ci_low": vs_pool["ci_low"],
                "pool_ci_high": vs_pool["ci_high"],
                "delta_vs_neighbor": vs_neighbor["mean_delta"],
                "neighbor_ci_low": vs_neighbor["ci_low"],
                "neighbor_ci_high": vs_neighbor["ci_high"],
                "best_iteration": split_log["best_iteration"],
                "training_seconds": split_log["training_seconds"],
                "paired_searches": vs_pctr["paired_searches"],
            }
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    print(f"saved {ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
