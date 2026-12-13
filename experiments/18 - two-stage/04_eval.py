"""NDCG of P(action) * (1 + 2 * P(contact | action)) versus pCTR and exp25."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search, paired_delta_vs_pctr

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REF = ROOT.parent / "14 - sparse-text" / "artifacts" / "predictions"
REPEATS = 2000
SEED = 2026


def paired_delta(frame: pd.DataFrame, scores: np.ndarray, baseline: np.ndarray) -> dict:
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
        "baseline_ndcg": float(aligned["baseline"].mean()),
    }


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as f:
        train_log = json.load(f)

    rows = []
    columns = train_log["columns"]
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        split_log = train_log["splits"][split]
        val_X = data["val_X"][columns]
        action = lgb.Booster(model_file=str(ARTIFACTS / f"model_{split}_action.txt"))
        contact = lgb.Booster(model_file=str(ARTIFACTS / f"model_{split}_contact.txt"))
        scores = action.predict(
            val_X, num_iteration=split_log["action_best_iteration"]
        ) * (
            1.0
            + 2.0
            * contact.predict(val_X, num_iteration=split_log["contact_best_iteration"])
        )
        ref = pd.read_csv(REF / f"{split}_all.csv")
        joined = meta.merge(
            ref, on=["search_id", "item_id"], how="left", validate="1:1"
        )
        if joined["score"].isna().any():
            raise RuntimeError(f"split {split} does not match exp25 predictions")
        vs_pctr = paired_delta_vs_pctr(meta, scores, seed=SEED, repeats=REPEATS)
        vs_25 = paired_delta(meta, scores, joined["score"].to_numpy())
        row = {
            "split": split,
            "model_ndcg@10": vs_pctr["model_ndcg"],
            "pctr_ndcg@10": vs_pctr["pctr_ndcg"],
            "delta_vs_pctr": vs_pctr["mean_delta"],
            "pctr_ci_low": vs_pctr["ci_low"],
            "pctr_ci_high": vs_pctr["ci_high"],
            "ndcg_25": vs_25["baseline_ndcg"],
            "delta_vs_25": vs_25["mean_delta"],
            "ci25_low": vs_25["ci_low"],
            "ci25_high": vs_25["ci_high"],
            "paired_searches": vs_pctr["paired_searches"],
            "action_best_iteration": split_log["action_best_iteration"],
            "contact_best_iteration": split_log["contact_best_iteration"],
            "train_contacts": split_log["train_contacts"],
            "val_contacts": split_log["val_contacts"],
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
