"""NDCG, paired deltas vs pCTR and vs the in-run exp18 base, saved predictions."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search, paired_delta_vs_pctr

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
PREDICTIONS = ARTIFACTS / "predictions"
PREDICTIONS.mkdir(exist_ok=True)
REPEATS = 2000
SEED = 2026
VARIANTS = ["base", "word", "bm25", "char", "word_bm25", "all"]


def paired_delta(
    frame: pd.DataFrame,
    scores: np.ndarray,
    baseline: np.ndarray,
) -> dict[str, float | int]:
    model = ndcg_at_10_per_search(frame, scores)
    base = ndcg_at_10_per_search(frame, baseline)
    aligned = pd.concat(
        [model.rename("model"), base.rename("baseline")],
        axis=1,
        join="inner",
    ).dropna()
    delta = (aligned["model"] - aligned["baseline"]).to_numpy()
    rng = np.random.default_rng(SEED)
    boots = rng.choice(delta, size=(REPEATS, len(delta)), replace=True).mean(axis=1)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_delta": float(delta.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "paired_searches": len(delta),
        "baseline_ndcg": float(aligned["baseline"].mean()),
        "model_ndcg": float(aligned["model"].mean()),
    }


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as f:
        train_log = json.load(f)

    rows = []
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        saved = {}
        for variant in VARIANTS:
            columns = train_log["variants"][variant]["columns"]
            model = lgb.Booster(
                model_file=str(ARTIFACTS / f"model_{split}_{variant}.txt")
            )
            scores = model.predict(data["val_X"][columns])
            saved[variant] = scores
            pred = meta[["search_id", "item_id"]].copy()
            pred["score"] = scores
            path = PREDICTIONS / f"{split}_{variant}.csv"
            pred.to_csv(path, index=False)
            print(f"saved {path}", flush=True)

        base_scores = saved["base"]
        for variant in VARIANTS:
            vs_pctr = paired_delta_vs_pctr(
                meta, saved[variant], seed=SEED, repeats=REPEATS
            )
            vs_base = paired_delta(meta, saved[variant], base_scores)
            split_log = train_log["variants"][variant]["splits"][split]
            row = {
                "variant": variant,
                "split": split,
                "model_ndcg@10": vs_pctr["model_ndcg"],
                "pctr_ndcg@10": vs_pctr["pctr_ndcg"],
                "delta_vs_pctr": vs_pctr["mean_delta"],
                "pctr_ci_low": vs_pctr["ci_low"],
                "pctr_ci_high": vs_pctr["ci_high"],
                "delta_vs_base": vs_base["mean_delta"],
                "base_ci_low": vs_base["ci_low"],
                "base_ci_high": vs_base["ci_high"],
                "paired_searches": vs_pctr["paired_searches"],
                "best_iteration": split_log["best_iteration"],
                "training_seconds": split_log["training_seconds"],
                "feature_seconds": data["feature_seconds"],
                "bootstrap_repeats": REPEATS,
            }
            rows.append(row)
            print(row, flush=True)

    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    print(f"saved {ROOT / 'metrics.csv'}")
    (ARTIFACTS / "features.pkl").unlink(missing_ok=True)
    (ARTIFACTS / "extras.pkl").unlink(missing_ok=True)
    print("removed features.pkl and extras.pkl")


if __name__ == "__main__":
    main()
