"""NDCG@10 of the compatibility model against experiment 20 ce_list."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REF_MODELS = ROOT.parent / "20 - ce-feature" / "artifacts"
REPEATS = 2000
SEED = 2026
VARIANT = "compat"


def baseline_columns(features: dict) -> list[str]:
    return (
        features["base_features"] + features["extra_features"] + features["ce_features"]
    )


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
        "paired_searches": len(delta),
    }


def subset(scores: pd.Series, search_ids) -> pd.Series:
    return scores.loc[scores.index.isin(search_ids)]


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    with (ARTIFACTS / "train_log.json").open(encoding="utf-8") as f:
        train_log = json.load(f)

    with (REF_MODELS / "train_log.json").open(encoding="utf-8") as f:
        ref_log = json.load(f)

    rows = []
    spec = train_log["variants"][VARIANT]
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        days = meta["day"].unique()
        if len(days) != 1:
            raise RuntimeError(f"split {split} has days {list(days)}")
        ref_iter = ref_log["variants"]["ce_list"]["splits"][split]["best_iteration"]
        base_model = lgb.Booster(
            model_file=str(REF_MODELS / f"model_{split}_ce_list.txt")
        )
        base_scores = base_model.predict(
            data["val_X"][baseline_columns(features)],
            num_iteration=ref_iter,
        )
        model = lgb.Booster(model_file=str(ARTIFACTS / f"model_{split}_{VARIANT}.txt"))
        scores = model.predict(
            data["val_X"][spec["columns"]],
            num_iteration=spec["splits"][split]["best_iteration"],
        )
        official_model = ndcg_at_10_per_search(meta, scores)
        official_base = ndcg_at_10_per_search(meta, base_scores)

        contact_ids = meta.loc[meta["target"].eq(3), "search_id"].unique()
        click_ids = meta.loc[meta["target"].eq(1), "search_id"].unique()
        click_only = np.setdiff1d(click_ids, contact_ids)
        segment_ids = {
            name: meta.loc[meta["segment"].eq(name), "search_id"].unique()
            for name in ("no_history", "history", "recent")
        }
        click_gain = meta.copy()
        click_gain["target"] = np.where(meta["target"].eq(1), 1, 0)
        contact_gain = meta.copy()
        contact_gain["target"] = np.where(meta["target"].eq(3), 3, 0)

        slices = {
            "all": (official_model, official_base),
            "contact_searches": (
                subset(official_model, contact_ids),
                subset(official_base, contact_ids),
            ),
            "click_only": (
                subset(official_model, click_only),
                subset(official_base, click_only),
            ),
            "gain_click": (
                ndcg_at_10_per_search(click_gain, scores),
                ndcg_at_10_per_search(click_gain, base_scores),
            ),
            "gain_contact": (
                ndcg_at_10_per_search(contact_gain, scores),
                ndcg_at_10_per_search(contact_gain, base_scores),
            ),
        }
        for name, ids in segment_ids.items():
            slices[name] = (subset(official_model, ids), subset(official_base, ids))

        split_log = spec["splits"][split]
        day = int(days[0])
        for name, (model_ndcg, base_ndcg) in slices.items():
            stats = paired(model_ndcg, base_ndcg)
            row = {
                "variant": VARIANT,
                "split": split,
                "day": day,
                "slice": name,
                **stats,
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
