"""NDCG@10 of each ablation against the ce_list control from this run."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EXP14 = ROOT.parent / "14 - sparse-text" / "artifacts" / "predictions"
REPEATS = 2000
SEED = 2026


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


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as fh:
        train_log = json.load(fh)

    rows = []
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        ref = pd.read_csv(
            EXP14 / f"{split}_all.csv",
            dtype={"search_id": "string", "item_id": "string"},
        )
        joined = meta.merge(
            ref, on=["search_id", "item_id"], how="left", validate="1:1"
        )
        if joined["score"].isna().any():
            raise RuntimeError(f"split {split} does not match exp25 predictions")
        per_25 = ndcg_at_10_per_search(meta, joined["score"].to_numpy())

        saved = {}
        for name, spec in train_log["variants"].items():
            model = lgb.Booster(
                model_file=str(ARTIFACTS / spec["splits"][split]["model_path"])
            )
            scores = model.predict(
                data["val_X"][spec["columns"]],
                num_iteration=spec["splits"][split]["best_iteration"],
            )
            saved[name] = ndcg_at_10_per_search(meta, scores)

        control = saved["ce_list"]
        for name, per_model in saved.items():
            vs_control = paired(per_model, control)
            vs_25 = paired(per_model, per_25)
            split_log = train_log["variants"][name]["splits"][split]
            row = {
                "variant": name,
                "split": split,
                "model_ndcg@10": vs_control["model_ndcg@10"],
                "ce_list_ndcg@10": vs_control["baseline_ndcg@10"],
                "delta_vs_ce_list": vs_control["delta"],
                "ci_low": vs_control["ci_low"],
                "ci_high": vs_control["ci_high"],
                "ndcg_25": vs_25["baseline_ndcg@10"],
                "delta_vs_25": vs_25["delta"],
                "ci25_low": vs_25["ci_low"],
                "ci25_high": vs_25["ci_high"],
                "paired_searches": vs_control["paired_searches"],
                "best_iteration": split_log["best_iteration"],
                "training_seconds": split_log["training_seconds"],
                "published_ndcg": data["published_ndcg"],
                "bootstrap_repeats": REPEATS,
            }
            rows.append(row)
            print(row, flush=True)

    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    print(f"saved {ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
