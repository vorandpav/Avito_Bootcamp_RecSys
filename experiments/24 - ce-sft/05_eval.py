"""NDCG@10 of the fine-tuned logit against the zero-shot ce_list from this run and experiment 14."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10, ndcg_at_10_per_search

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EXP14 = ROOT.parent / "14 - sparse-text" / "artifacts" / "predictions"
EXP20 = ROOT.parent / "20 - ce-feature"
REPEATS = 2000
SEED = 2026
PUBLISHED = {"A": (184, 0.28648), "B": (243, 0.29098)}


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
        published_iter, published_ndcg = PUBLISHED[split]
        published = lgb.Booster(
            model_file=str(EXP20 / "artifacts" / f"model_{split}_ce_list.txt")
        )
        published_score = ndcg_at_10(
            meta,
            published.predict(
                data["val_X"][features["ce_list_columns"]],
                num_iteration=published_iter,
            ),
        )
        if abs(published_score - published_ndcg) > 0.001:
            raise RuntimeError(
                f"split {split}: published NDCG {published_score:.5f} != {published_ndcg}"
            )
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
        per_published = ndcg_at_10_per_search(
            meta,
            published.predict(
                data["val_X"][features["ce_list_columns"]],
                num_iteration=published_iter,
            ),
        )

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

        for name, per_model in saved.items():
            vs_control = paired(per_model, saved["ce_list"])
            vs_published = paired(per_model, per_published)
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
                "published_ndcg": vs_published["baseline_ndcg@10"],
                "delta_vs_published": vs_published["delta"],
                "pub_ci_low": vs_published["ci_low"],
                "pub_ci_high": vs_published["ci_high"],
                "ndcg_25": vs_25["baseline_ndcg@10"],
                "delta_vs_25": vs_25["delta"],
                "ci25_low": vs_25["ci_low"],
                "ci25_high": vs_25["ci_high"],
                "paired_searches": vs_control["paired_searches"],
                "best_iteration": split_log["best_iteration"],
                "training_seconds": split_log["training_seconds"],
                "logit_corr": data["logit_corr"],
                "bootstrap_repeats": REPEATS,
            }
            rows.append(row)
            print(row, flush=True)

    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    (ARTIFACTS / "features.pkl").unlink(missing_ok=True)
    print(f"saved {ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
