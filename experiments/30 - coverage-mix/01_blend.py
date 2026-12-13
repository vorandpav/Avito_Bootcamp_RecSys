"""Mix ce_list and the neighbor model by how many rows have a neighbor.

Scores are centered inside each search before the mix, so a wider model
does not win by scale. Labels of the mix are the same validation rows.
"""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EXP20 = ROOT.parent / "20 - ce-feature" / "artifacts"
EXP29 = ROOT.parent / "29 - overlap-stack" / "artifacts"
REPEATS = 2000
SEED = 2026
SPARSE = 0.15


def list_z(search_id: pd.Series, scores: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"search_id": search_id.to_numpy(), "score": scores})
    grouped = frame.groupby("search_id", sort=False)["score"]
    std = grouped.transform("std").fillna(1.0).replace(0, 1.0)
    return ((frame["score"] - grouped.transform("mean")) / std).to_numpy()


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
        "model_ndcg": float(aligned["model"].mean()),
        "baseline_ndcg": float(aligned["baseline"].mean()),
        "paired_searches": len(aligned),
    }


def coverage(search_id: pd.Series, neighbor: pd.Series) -> np.ndarray:
    frame = pd.DataFrame(
        {
            "search_id": np.asarray(search_id),
            "present": np.isfinite(np.asarray(neighbor, dtype=float)),
        }
    )
    return (
        frame.groupby("search_id", sort=False)["present"].transform("mean").to_numpy()
    )


def main() -> None:
    with (EXP29 / "features.pkl").open("rb") as fh:
        features = pickle.load(fh)
    rows = []
    ARTIFACTS.mkdir(exist_ok=True)
    for split, data in features["splits"].items():
        meta = data["val_meta"]
        val = data["val_X"]
        ce_model = lgb.Booster(model_file=str(EXP20 / f"model_{split}_ce_list.txt"))
        neighbor_model = lgb.Booster(
            model_file=str(EXP29 / f"model_{split}_neighbor.txt")
        )
        ce_cols = ce_model.feature_name()
        neighbor_cols = neighbor_model.feature_name()
        ce_raw = ce_model.predict(val[ce_cols])
        neighbor_raw = neighbor_model.predict(val[neighbor_cols])
        ce_z = list_z(meta["search_id"], ce_raw)
        neighbor_z = list_z(meta["search_id"], neighbor_raw)
        weight = coverage(meta["search_id"], val["neighbor_best"])
        mixes = {
            "ce_list": ce_z,
            "neighbor": neighbor_z,
            "half": 0.5 * ce_z + 0.5 * neighbor_z,
            "weighted": weight * neighbor_z + (1.0 - weight) * ce_z,
        }
        sparse_row = weight < SPARSE
        by_search = pd.Series(weight).groupby(np.asarray(meta["search_id"]), sort=False)
        for name, scores in mixes.items():
            overall = paired(meta, scores, neighbor_z)
            held = meta.iloc[np.flatnonzero(sparse_row)].copy()
            sparse_delta = paired(held, scores[sparse_row], neighbor_z[sparse_row])
            row = {
                "variant": name,
                "split": split,
                "model_ndcg@10": overall["model_ndcg"],
                "delta_vs_neighbor": overall["mean_delta"],
                "neighbor_ci_low": overall["ci_low"],
                "neighbor_ci_high": overall["ci_high"],
                "sparse_ndcg@10": sparse_delta["model_ndcg"],
                "sparse_delta_vs_neighbor": sparse_delta["mean_delta"],
                "sparse_ci_low": sparse_delta["ci_low"],
                "sparse_ci_high": sparse_delta["ci_high"],
                "sparse_searches": sparse_delta["paired_searches"],
                "mean_coverage": float(by_search.first().mean()),
            }
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    (ARTIFACTS / "blend.json").write_text(
        json.dumps({"sparse_threshold": SPARSE, "seed": SEED}, indent=2),
        encoding="utf-8",
    )
    print(f"saved {ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
