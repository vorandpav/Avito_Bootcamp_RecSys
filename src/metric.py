import numpy as np
import pandas as pd


def ndcg_at_10_per_search(
    frame: pd.DataFrame,
    score: str | np.ndarray | pd.Series,
) -> pd.Series:
    data = frame[["search_id", "item_id", "target"]].copy()
    if isinstance(score, str):
        data["_score"] = frame[score].to_numpy()
    else:
        data["_score"] = np.asarray(score, dtype=float)
    data["_score"] = data["_score"].astype(float).fillna(-np.inf)

    discounts = 1 / np.log2(np.arange(2, 12))
    values = []
    search_ids = []
    for search_id, group in data.groupby("search_id", sort=False):
        gains = group["target"].to_numpy(dtype=float)
        ideal = np.sort(gains)[::-1][:10]
        idcg = float(np.dot(ideal, discounts[: len(ideal)]))
        if idcg == 0:
            values.append(np.nan)
            search_ids.append(search_id)
            continue
        order = np.lexsort(
            (group["item_id"].astype(str).to_numpy(), -group["_score"].to_numpy())
        )
        ranked = gains[order[:10]]
        values.append(float(np.dot(ranked, discounts[: len(ranked)])) / idcg)
        search_ids.append(search_id)

    return pd.Series(
        values, index=pd.Index(search_ids, name="search_id"), name="ndcg@10"
    )


def ndcg_at_10(frame: pd.DataFrame, score: str | np.ndarray | pd.Series) -> float:
    return float(ndcg_at_10_per_search(frame, score).mean())


def paired_delta_vs_pctr(
    frame: pd.DataFrame,
    scores: np.ndarray | pd.Series,
    seed: int = 2026,
    repeats: int = 500,
) -> dict[str, float | int]:
    model = ndcg_at_10_per_search(frame, scores)
    baseline = ndcg_at_10_per_search(frame, "pctr")
    aligned = pd.concat(
        [model.rename("model"), baseline.rename("baseline")],
        axis=1,
        join="inner",
    ).dropna()
    delta = (aligned["model"] - aligned["baseline"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(delta, size=(repeats, len(delta)), replace=True).mean(axis=1)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {
        "mean_delta": float(delta.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "paired_searches": len(delta),
        "pctr_ndcg": float(aligned["baseline"].mean()),
        "model_ndcg": float(aligned["model"].mean()),
    }
