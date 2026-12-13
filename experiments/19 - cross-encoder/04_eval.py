"""NDCG of baseline, cross-encoder, and two within-search blends.

Scores are min-max normalized inside each search's top-50 before mixing.
Items past rank 50 keep their baseline order and stay below the reranked block.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.metric import ndcg_at_10_per_search, paired_delta_vs_pctr

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
TOP_K = 50
REPEATS = 2000
SEED = 2026
VARIANTS = ("baseline", "ce", "blend25", "blend50")


def _norm(values: np.ndarray) -> np.ndarray:
    lo = values.min()
    hi = values.max()
    if hi - lo <= 1e-12:
        return np.full(len(values), 0.5)
    return (values - lo) / (hi - lo)


def _variant_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    frame = frame.reset_index(drop=True)
    scores = {name: np.empty(len(frame), dtype=np.float64) for name in VARIANTS}
    scores["baseline"] = frame["score"].to_numpy(dtype=np.float64)
    for positions in frame.groupby("search_id", sort=False).indices.values():
        base = frame["score"].to_numpy()[positions]
        rank = frame["rank"].to_numpy()[positions]
        ce = frame["ce_score"].to_numpy(dtype=np.float64)[positions]
        top = rank < TOP_K
        if not np.isfinite(ce[top]).all():
            raise RuntimeError("cross-encoder score missing inside top-50")
        base_n = _norm(base[top])
        ce_n = _norm(ce[top])
        outside = np.flatnonzero(~top)
        top_pos = positions[top]
        for name, mixed in (
            ("ce", ce_n),
            ("blend25", 0.75 * base_n + 0.25 * ce_n),
            ("blend50", 0.50 * base_n + 0.50 * ce_n),
        ):
            scores[name][top_pos] = mixed
            scores[name][positions[outside]] = -rank[outside].astype(np.float64)
    return scores


def _paired(frame: pd.DataFrame, scores: np.ndarray, baseline: np.ndarray) -> dict:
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
        "ndcg": float(aligned["model"].mean()),
        "baseline_ndcg": float(aligned["baseline"].mean()),
        "delta": float(delta.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "paired_searches": len(delta),
    }


def _self_check() -> None:
    frame = pd.DataFrame(
        {
            "search_id": ["s", "s", "s"],
            "item_id": ["a", "b", "c"],
            "target": [0, 3, 0],
            "pctr": [0.1, 0.2, 0.3],
            "score": [0.9, 0.2, 0.1],
            "rank": [0, 1, 2],
            "ce_score": [0.0, 5.0, 1.0],
        }
    )
    built = _variant_scores(frame)
    order = np.lexsort((frame["item_id"].to_numpy(), -built["ce"]))
    if frame["item_id"].to_numpy()[order][0] != "b":
        raise RuntimeError("cross-encoder did not promote the high-logit item")
    print("blend self-check ok", flush=True)


def main() -> None:
    _self_check()
    with (ARTIFACTS / "scored.pkl").open("rb") as f:
        scored = pickle.load(f)
    rows = []
    for split, frame in scored["splits"].items():
        contact_ids = set(
            frame.loc[frame["target"] == 3, "search_id"].drop_duplicates()
        )
        subsets = {
            "all": frame,
            "contact": frame.loc[frame["search_id"].isin(contact_ids)].copy(),
        }
        built = _variant_scores(frame)
        for subset, part in subsets.items():
            if subset == "all":
                part_scores = built
            else:
                mask = frame["search_id"].isin(contact_ids).to_numpy()
                part_scores = {name: values[mask] for name, values in built.items()}
            baseline = part_scores["baseline"]
            for name in VARIANTS:
                vs_25 = _paired(part, part_scores[name], baseline)
                vs_pctr = paired_delta_vs_pctr(
                    part, part_scores[name], seed=SEED, repeats=REPEATS
                )
                row = {
                    "split": split,
                    "subset": subset,
                    "variant": name,
                    "ndcg@10": vs_25["ndcg"],
                    "delta_vs_25": vs_25["delta"],
                    "ci_low": vs_25["ci_low"],
                    "ci_high": vs_25["ci_high"],
                    "paired_searches": vs_25["paired_searches"],
                    "pctr_ndcg@10": vs_pctr["pctr_ndcg"],
                    "delta_vs_pctr": vs_pctr["mean_delta"],
                    "model": scored["model"],
                    "score_seconds": scored["seconds"],
                    "bootstrap_repeats": REPEATS,
                }
                rows.append(row)
                print(row, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False)
    (ARTIFACTS / "candidates.pkl").unlink(missing_ok=True)
    meta = {
        "model": scored["model"],
        "score_seconds": scored["seconds"],
        "top_k": TOP_K,
        "weights": {"blend25": [0.75, 0.25], "blend50": [0.5, 0.5]},
    }
    (ARTIFACTS / "eval_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"saved {ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
