"""ce_list features from experiment 20, plus four ablations.

Feature functions of experiment 20 are imported and not modified.
New columns:
- listwise token overlap and IDF coverage (IDF fit on train titles only);
- within-list market structure;
- past shows of the same item, ordered by day then age (no later day);
- dropping location_id is a column subset at train time.
"""

import importlib.util
import json
import pickle
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import load_train, temporal_split
from src.metric import ndcg_at_10

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
EXP20 = ROOT.parent / "20 - ce-feature"
PUBLISHED = {"A": 0.28648, "B": 0.29098}
TOLERANCE = 0.001
MIN_DF = 2

TOK_FEATURES = [
    "token_overlap_rank",
    "token_overlap_z",
    "token_overlap_gap",
    "idf_cov",
    "idf_cov_rank",
    "idf_cov_z",
    "idf_cov_gap",
]
MARKET_FEATURES = [
    "list_size",
    "dup_title",
    "dup_price",
    "full_match_share",
    "pctr_gap_to_max",
    "pctr_share",
    "price_rel_med",
]
PAST_FEATURES = [
    "n_shows_before",
    "pctr_delta_prev",
    "age_gap_prev_h",
    "pctr_delta_mean_before",
]


def load_exp31():
    path = EXP20 / "01_features.py"
    spec = importlib.util.spec_from_file_location("exp31_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listwise_high(frame: pd.DataFrame, column: str, prefix: str) -> None:
    grouped = frame.groupby("search_id", sort=False)[column]
    frame[f"{prefix}_rank"] = grouped.rank(method="average", ascending=False)
    mean = grouped.transform("mean")
    std = grouped.transform("std").fillna(1.0).replace(0, 1.0)
    frame[f"{prefix}_z"] = (frame[column] - mean) / std
    frame[f"{prefix}_gap"] = grouped.transform("max") - frame[column]


def add_market(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    grouped = frame.groupby("search_id", sort=False)
    frame["list_size"] = grouped["item_id"].transform("size").astype("float64")
    frame["_title_key"] = frame["title"].fillna("").astype(str).str.lower()
    frame["dup_title"] = (
        frame.groupby(["search_id", "_title_key"], sort=False)["item_id"]
        .transform("size")
        .astype("float64")
    )
    frame["dup_price"] = (
        frame.groupby(["search_id", "_raw_price"], sort=False)["item_id"]
        .transform("size")
        .astype("float64")
    )
    frame["full_match_share"] = (
        frame["token_overlap"]
        .ge(0.999)
        .groupby(frame["search_id"], sort=False)
        .transform("mean")
    )
    frame["pctr_gap_to_max"] = grouped["pctr"].transform("max") - frame["pctr"]
    total = grouped["pctr"].transform("sum").replace(0, np.nan)
    frame["pctr_share"] = frame["pctr"] / total
    frame["price_rel_med"] = frame["price"] - grouped["price"].transform("median")
    return frame.drop(columns=["_title_key"])


def add_item_past(frame: pd.DataFrame) -> dict:
    """Earlier shows of the same item. A later calendar day is never past."""
    work = frame[["item_id", "day", "item_age_days", "search_id", "pctr"]].copy()
    by_age = work.sort_values(
        ["item_id", "item_age_days", "search_id"], kind="mergesort"
    )
    age_group = by_age.groupby("item_id", sort=False)
    age_prev_day = age_group["day"].shift(1)
    age_inversions = int((by_age["day"] < age_prev_day).sum())

    work = work.sort_values(
        ["item_id", "day", "item_age_days", "search_id"], kind="mergesort"
    )
    grouped = work.groupby("item_id", sort=False)
    n_before = grouped.cumcount()
    prev_pctr = grouped["pctr"].shift(1)
    prev_age = grouped["item_age_days"].shift(1)
    prev_day = grouped["day"].shift(1)
    mean_before = (grouped["pctr"].cumsum() - work["pctr"]) / n_before.replace(
        0, np.nan
    )
    frame["n_shows_before"] = n_before.astype("float64")
    frame["pctr_delta_prev"] = (work["pctr"] - prev_pctr).astype("float64")
    frame["age_gap_prev_h"] = ((work["item_age_days"] - prev_age) * 24).astype(
        "float64"
    )
    frame["pctr_delta_mean_before"] = (work["pctr"] - mean_before).astype("float64")

    day_max = grouped["day"].transform("max")
    day_min = grouped["day"].transform("min")
    has_past = n_before.gt(0)
    stats = {
        "age_order_day_inversions": age_inversions,
        "rows": len(frame),
        "share_with_past": float(has_past.mean()),
        "share_past_from_earlier_day": float(
            (has_past & prev_day.lt(work["day"])).mean()
        ),
        "share_with_later_day_in_file": float(day_max.gt(work["day"]).mean()),
        "by_day": {},
    }
    for day, idx in work.groupby("day", sort=True).groups.items():
        stats["by_day"][str(int(day))] = {
            "share_with_past": float(has_past.loc[idx].mean()),
            "share_past_from_earlier_day": float(
                (has_past.loc[idx] & prev_day.loc[idx].lt(work.loc[idx, "day"])).mean()
            ),
            "share_with_later_day_in_file": float(day_max.loc[idx].gt(day).mean()),
            "share_item_also_on_earlier_day": float(
                work.loc[idx, "day"].gt(day_min.loc[idx]).mean()
            ),
        }
    return stats


def fit_idf(titles: pd.Series) -> dict[str, float]:
    counts: Counter[str] = Counter()
    texts = titles.fillna("").astype(str).str.lower()
    n_docs = len(texts)
    for text in texts:
        seen = set(text.split())
        if seen:
            counts.update(seen)
    idf = {}
    for token, df in counts.items():
        if df < MIN_DF:
            continue
        idf[token] = float(np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))
    return idf


def idf_coverage(
    query: pd.Series, title: pd.Series, idf: dict[str, float]
) -> np.ndarray:
    out = np.zeros(len(query), dtype=np.float64)
    queries = query.fillna("").astype(str).str.lower().to_numpy()
    titles = title.fillna("").astype(str).str.lower().to_numpy()
    for i, (qtext, ttext) in enumerate(zip(queries, titles, strict=True)):
        qset = set(qtext.split())
        if not qset:
            continue
        tset = set(ttext.split())
        num = 0.0
        den = 0.0
        for token in qset:
            weight = idf.get(token)
            if weight is None:
                continue
            den += weight
            if token in tset:
                num += weight
        if den > 0:
            out[i] = num / den
    return out


def attach_idf(frame: pd.DataFrame, idf: dict[str, float]) -> pd.DataFrame:
    frame = frame.copy()
    frame["idf_cov"] = idf_coverage(frame["query"], frame["title"], idf)
    listwise_high(frame, "idf_cov", "idf_cov")
    return frame


def ce_list_columns(features) -> list[str]:
    return features.BASE_FEATURES + features.EXTRA_FEATURES + features.CE_FEATURES


def prepare(features) -> tuple[pd.DataFrame, dict]:
    frame = load_train(features.BASE_COLUMNS)
    frame = features.attach_ce(frame)
    frame = features.add_ce_listwise(frame)
    frame["_raw_price"] = frame["price"]
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for column in features.LOG_COLS:
        frame[column] = np.log1p(frame[column].fillna(0).clip(lower=0))
    frame = features.add_listwise(frame)
    frame = features.add_text(frame)
    listwise_high(frame, "token_overlap", "token_overlap")
    frame = add_market(frame)
    past_stats = add_item_past(frame)
    return frame, past_stats


def check_published(
    split: str, val: pd.DataFrame, columns: list[str], iteration: int
) -> float:
    model = lgb.Booster(
        model_file=str(EXP20 / "artifacts" / f"model_{split}_ce_list.txt")
    )
    scores = model.predict(val[columns], num_iteration=iteration)
    score = ndcg_at_10(val, scores)
    published = PUBLISHED[split]
    if abs(score - published) > TOLERANCE:
        raise RuntimeError(
            f"split {split}: saved ce_list NDCG {score:.5f} != published {published}"
        )
    print(f"split {split} published ce_list NDCG {score:.5f}", flush=True)
    return score


def main() -> None:
    features = load_exp31()
    columns = ce_list_columns(features)
    with (EXP20 / "artifacts" / "train_log.json").open(encoding="utf-8") as fh:
        published_log = json.load(fh)
    frame, past_stats = prepare(features)
    kept = columns + TOK_FEATURES + MARKET_FEATURES + PAST_FEATURES
    out = {
        "ce_list_columns": columns,
        "tok_features": TOK_FEATURES,
        "market_features": MARKET_FEATURES,
        "past_features": PAST_FEATURES,
        "categorical": features.CATEGORICAL,
        "past_stats": past_stats,
        "splits": {},
    }
    print("past", {k: past_stats[k] for k in past_stats if k != "by_day"}, flush=True)

    for split in ("A", "B"):
        print(f"split {split}", flush=True)
        train, val = temporal_split(frame, split)
        fitted = features.fit_retrieval(train["title"])
        word, bm25, char, info = features.apply_retrieval(
            train["query"], train["title"], fitted
        )
        train = train.copy()
        train["word_tfidf"] = word
        train["bm25"] = bm25
        train["char_tfidf"] = char
        word, bm25, char, val_info = features.apply_retrieval(
            val["query"], val["title"], fitted
        )
        del fitted
        val = val.copy()
        val["word_tfidf"] = word
        val["bm25"] = bm25
        val["char_tfidf"] = char
        idf = fit_idf(train["title"])
        train = attach_idf(train, idf)
        val = attach_idf(val, idf)
        train, val = features.encode_categoricals(train, val)
        iteration = published_log["variants"]["ce_list"]["splits"][split][
            "best_iteration"
        ]
        published_ndcg = check_published(split, val, columns, iteration)
        out["splits"][split] = {
            "train_X": train[kept].reset_index(drop=True),
            "val_X": val[kept].reset_index(drop=True),
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "val_meta": val[["search_id", "item_id", "pctr", "target"]].reset_index(
                drop=True
            ),
            "feature_seconds": info["seconds"] + val_info["seconds"],
            "idf_vocab": len(idf),
            "published_ndcg": published_ndcg,
            "published_iteration": iteration,
        }
        print(
            split,
            "idf",
            len(idf),
            "seconds",
            out["splits"][split]["feature_seconds"],
            flush=True,
        )
        del train, val, idf

    with (ARTIFACTS / "features.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    (ARTIFACTS / "past_stats.json").write_text(
        json.dumps(past_stats, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
