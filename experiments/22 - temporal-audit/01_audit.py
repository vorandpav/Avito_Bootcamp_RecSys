"""Distribution shift and saved-model checks for ce_list. No training."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EXP20 = ROOT / "experiments" / "20 - ce-feature"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

ID_DTYPES = {"search_id": "string", "item_id": "string"}
COLS = [
    "search_id",
    "item_id",
    "day",
    "category",
    "location_id",
    "pctr",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
LOG_COLS = [
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
]
OBSERVED = [
    "pctr",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
QS = (0.05, 0.25, 0.5, 0.75, 0.95)
KS_N = 400_000
SEED = 2026

# ce_list NDCG by history segment, baseline column of experiment 21 metrics.csv.
SEGMENT_NDCG = {
    "A": {
        "no_history": 0.2582552049271237,
        "history": 0.2827956112899152,
        "recent": 0.3040759324646741,
        "n": {"no_history": 927, "history": 2920, "recent": 2091},
    },
    "B": {
        "no_history": 0.27514283278920787,
        "history": 0.2913064570112323,
        "recent": 0.29713034985923015,
        "n": {"no_history": 1013, "history": 2971, "recent": 2413},
    },
}


def quantiles(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {f"p{int(q * 100):02d}": np.nan for q in QS} | {"n_obs": 0}
    pct = np.quantile(finite, QS)
    return {
        "n_obs": len(finite),
        "p05": float(pct[0]),
        "p25": float(pct[1]),
        "p50": float(pct[2]),
        "p75": float(pct[3]),
        "p95": float(pct[4]),
    }


def ks(left: np.ndarray, right: np.ndarray) -> float:
    rng = np.random.default_rng(SEED)
    a = left[np.isfinite(left)]
    b = right[np.isfinite(right)]
    if len(a) < 50 or len(b) < 50:
        return float("nan")
    if len(a) > KS_N:
        a = rng.choice(a, KS_N, replace=False)
    if len(b) > KS_N:
        b = rng.choice(b, KS_N, replace=False)
    return float(ks_2samp(a, b, method="asymp").statistic)


def as_float(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype=np.float64)


def model_view(series: pd.Series, log: bool) -> np.ndarray:
    values = as_float(series)
    if not log:
        return values
    filled = np.where(np.isfinite(values), values, 0.0)
    return np.log1p(np.clip(filled, 0, None))


def load_frame(path: Path, with_target: bool) -> pd.DataFrame:
    columns = COLS + (["target"] if with_target else [])
    frame = pd.read_csv(path, usecols=columns, dtype=ID_DTYPES)
    print(f"loaded {path.name} {len(frame)}", flush=True)
    return frame


def period_slices(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "d0_4": train,
        "d3": train.loc[train["day"].eq(3)],
        "d4": train.loc[train["day"].eq(4)],
        "d8_12": test,
    }


def values_for(frame: pd.DataFrame, feature: str, kind: str) -> np.ndarray:
    if kind == "raw":
        return as_float(frame[feature])
    return model_view(frame[feature], feature in LOG_COLS)


def numeric_tables(
    periods: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_rows = []
    view_rows = []
    for feature in OBSERVED:
        log = feature in LOG_COLS
        for name, frame in periods.items():
            raw = values_for(frame, feature, "raw")
            viewed = values_for(frame, feature, "view")
            observed_rows.append(
                {
                    "feature": feature,
                    "period": name,
                    "miss": float(np.isnan(raw).mean()) if len(raw) else np.nan,
                    **quantiles(raw),
                }
            )
            view_rows.append(
                {
                    "feature": feature,
                    "period": name,
                    "transformed": log,
                    "zero_share": float(np.mean(viewed == 0)) if log else np.nan,
                    **quantiles(viewed),
                }
            )
    observed = pd.DataFrame(observed_rows)
    viewed = pd.DataFrame(view_rows)
    for feature in OBSERVED:
        for kind, table in (("raw", observed), ("view", viewed)):
            base = values_for(periods["d0_4"], feature, kind)
            day3 = values_for(periods["d3"], feature, kind)
            day4 = values_for(periods["d4"], feature, kind)
            test = values_for(periods["d8_12"], feature, kind)
            mask = table["feature"].eq(feature)
            table.loc[mask, "ks_test_vs_d0_4"] = ks(test, base)
            table.loc[mask, "ks_test_vs_d4"] = ks(test, day4)
            table.loc[mask, "ks_d3_vs_d4"] = ks(day3, day4)
    return observed, viewed


def range_exceedance(periods: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    test = periods["d8_12"]
    references = {
        "d0_4": periods["d0_4"],
        "d0_3": periods["d0_4"].loc[periods["d0_4"]["day"].lt(4)],
    }
    features = OBSERVED + ["day"]
    for feature in features:
        log = feature in LOG_COLS
        test_values = (
            test["day"].to_numpy(dtype=np.float64)
            if feature == "day"
            else model_view(test[feature], log)
        )
        finite = test_values[np.isfinite(test_values)]
        for ref_name, ref in references.items():
            ref_values = (
                ref["day"].to_numpy(dtype=np.float64)
                if feature == "day"
                else model_view(ref[feature], log)
            )
            ref_finite = ref_values[np.isfinite(ref_values)]
            lo = float(ref_finite.min())
            hi = float(ref_finite.max())
            rows.append(
                {
                    "feature": feature,
                    "transformed": feature == "day" or log,
                    "reference": ref_name,
                    "ref_min": lo,
                    "ref_max": hi,
                    "test_below": float(np.mean(finite < lo)),
                    "test_above": float(np.mean(finite > hi)),
                    "test_n": len(finite),
                }
            )
    return pd.DataFrame(rows)


def by_day(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for day, part in frame.groupby("day", sort=True):
        hours = as_float(part["user_logcat_hours_since_view"])
        item_hours = as_float(part["user_item_hours_since_view"])
        observed = hours[np.isfinite(hours)]
        item_obs = item_hours[np.isfinite(item_hours)]
        gap = as_float(part["price_vs_user_logcat_median_7d"])
        gap_obs = gap[np.isfinite(gap)]
        rows.append(
            {
                "source": source,
                "day": int(day),
                "rows": len(part),
                "searches": int(part["search_id"].nunique()),
                "known": float(part["user_known"].eq(1).mean()),
                "history": float(part["user_history_present"].eq(1).mean()),
                "known_na": float(part["user_known"].isna().mean()),
                "history_na": float(part["user_history_present"].isna().mean()),
                "views_p50": float(part["user_views_7d"].median()),
                "logcat_views_p50": float(part["user_logcat_views_7d"].median()),
                "item_view_rate": float(part["user_item_views_7d"].gt(0).mean()),
                "logcat_hours_miss": float(np.isnan(hours).mean()),
                "logcat_hours_min": float(observed.min()) if len(observed) else np.nan,
                "logcat_hours_p50": float(np.median(observed))
                if len(observed)
                else np.nan,
                "logcat_hours_lt24": float(np.mean(observed <= 24))
                if len(observed)
                else np.nan,
                "logcat_hours_lt48": float(np.mean(observed <= 48))
                if len(observed)
                else np.nan,
                "item_hours_miss": float(np.isnan(item_hours).mean()),
                "item_hours_min": float(item_obs.min()) if len(item_obs) else np.nan,
                "item_hours_p50": float(np.median(item_obs))
                if len(item_obs)
                else np.nan,
                "share_miss": float(part["user_logcat_view_share_7d"].isna().mean()),
                "gap_miss": float(np.isnan(gap).mean()),
                "gap_p50": float(np.median(gap_obs)) if len(gap_obs) else np.nan,
                "pctr_p50": float(part["pctr"].median()),
                "pctr_p95": float(part["pctr"].quantile(0.95)),
            }
        )
    return pd.DataFrame(rows)


def rates(frame: pd.DataFrame) -> dict[str, float]:
    return {
        "rows": len(frame),
        "known": float(frame["user_known"].eq(1).mean()),
        "history": float(frame["user_history_present"].eq(1).mean()),
        "known_na": float(frame["user_known"].isna().mean()),
        "history_na": float(frame["user_history_present"].isna().mean()),
    }


def unknown_report(train: pd.DataFrame, test: pd.DataFrame, column: str) -> list[dict]:
    windows = {
        "day3_vs_d0_2": (train.loc[train["day"].eq(3)], train.loc[train["day"].le(2)]),
        "day4_vs_d0_3": (train.loc[train["day"].eq(4)], train.loc[train["day"].le(3)]),
        "test_vs_d0_4": (test, train),
        "test_vs_d0_3": (test, train.loc[train["day"].le(3)]),
    }
    rows = []
    for name, (frame, seen) in windows.items():
        known = set(seen[column].dropna().unique())
        values = frame[column]
        missing = values.isna()
        unseen = ~values.isin(known) & ~missing
        search_unseen = frame.loc[unseen, "search_id"].nunique()
        rows.append(
            {
                "column": column,
                "window": name,
                "rows": len(frame),
                "unseen_rows": float(unseen.mean()),
                "na_rows": float(missing.mean()),
                "unseen_ids": int(values.loc[unseen].nunique()),
                "seen_ids": len(known),
                "searches": int(frame["search_id"].nunique()),
                "searches_with_unseen": int(search_unseen),
            }
        )
    return rows


def frequency_shift(
    train: pd.DataFrame, test: pd.DataFrame, column: str, top_n: int
) -> pd.DataFrame:
    order = train[column].value_counts().head(top_n).index
    rows = []
    slices = period_slices(train, test)
    for value in order:
        row = {"column": column, "value": value}
        for name, frame in slices.items():
            row[f"share_{name}"] = float(frame[column].eq(value).mean())
            row[f"n_{name}"] = int(frame[column].eq(value).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def group_profile(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    part = frame[
        [
            column,
            "user_known",
            "user_history_present",
            "pctr",
            "user_views_7d",
            "user_logcat_views_7d",
            "user_item_views_7d",
            "user_logcat_hours_since_view",
            "user_logcat_view_share_7d",
            "price_vs_user_logcat_median_7d",
        ]
    ].copy()
    part["known_flag"] = part["user_known"].eq(1)
    part["history_flag"] = part["user_history_present"].eq(1)
    part["item_seen"] = part["user_item_views_7d"].gt(0)
    part["hours_na"] = part["user_logcat_hours_since_view"].isna()
    part["share_na"] = part["user_logcat_view_share_7d"].isna()
    part["gap_na"] = part["price_vs_user_logcat_median_7d"].isna()
    grouped = part.groupby(column, sort=False, dropna=False)
    return grouped.agg(
        n=("known_flag", "size"),
        known=("known_flag", "mean"),
        history=("history_flag", "mean"),
        pctr_p50=("pctr", "median"),
        views_p50=("user_views_7d", "median"),
        logcat_views_p50=("user_logcat_views_7d", "median"),
        item_view_rate=("item_seen", "mean"),
        hours_miss=("hours_na", "mean"),
        share_miss=("share_na", "mean"),
        gap_miss=("gap_na", "mean"),
        gap_p50=("price_vs_user_logcat_median_7d", "median"),
    )


def compare_groups(
    train: pd.DataFrame, test: pd.DataFrame, column: str, min_train: int, min_test: int
) -> pd.DataFrame:
    left = group_profile(train, column).add_suffix("_train")
    right = group_profile(test, column).add_suffix("_test")
    both = left.join(right, how="inner")
    both = both.loc[both["n_train"].ge(min_train) & both["n_test"].ge(min_test)].copy()
    for metric in (
        "known",
        "history",
        "pctr_p50",
        "views_p50",
        "logcat_views_p50",
        "item_view_rate",
        "hours_miss",
        "share_miss",
        "gap_miss",
        "gap_p50",
    ):
        both[f"d_{metric}"] = both[f"{metric}_test"] - both[f"{metric}_train"]
    both["test_row_share"] = both["n_test"] / len(test)
    return both.reset_index(names=column)


def shift_summary(table: pd.DataFrame, column: str) -> dict:
    weight = table["n_test"].to_numpy(dtype=np.float64)
    weight = weight / weight.sum()
    out: dict[str, float | int] = {"groups": len(table), "column": column}
    for metric in (
        "history",
        "known",
        "pctr_p50",
        "views_p50",
        "hours_miss",
        "gap_miss",
        "gap_p50",
    ):
        delta = table[f"d_{metric}"].to_numpy(dtype=np.float64)
        out[f"{metric}_wmean"] = float(np.nansum(weight * delta))
        out[f"{metric}_p50_abs"] = float(np.nanmedian(np.abs(delta)))
        out[f"{metric}_p90_abs"] = float(np.nanquantile(np.abs(delta), 0.9))
    large = table["d_history"].abs() > 0.05
    out["test_share_history_abs_gt_0.05"] = float(
        table.loc[large, "n_test"].sum() / table["n_test"].sum()
    )
    return out


def search_stats(frame: pd.DataFrame, name: str) -> dict:
    sizes = frame.groupby("search_id", sort=False).size()
    day_n = frame.groupby("search_id", sort=False)["day"].nunique()
    cat_n = frame.groupby("search_id", sort=False)["category"].nunique()
    loc_n = frame.groupby("search_id", sort=False)["location_id"].nunique()
    hist_n = frame.groupby("search_id", sort=False)["user_history_present"].nunique(
        dropna=False
    )
    values = sizes.to_numpy()
    return {
        "period": name,
        "rows": len(frame),
        "searches": len(sizes),
        "dup_pairs": int(frame.duplicated(["search_id", "item_id"]).sum()),
        "size_mean": float(values.mean()),
        "size_p50": float(np.median(values)),
        "size_p90": float(np.quantile(values, 0.9)),
        "size_p99": float(np.quantile(values, 0.99)),
        "size_max": int(values.max()),
        "share_size_gt_10": float(np.mean(values > 10)),
        "share_size_gt_50": float(np.mean(values > 50)),
        "searches_multi_day": int((day_n > 1).sum()),
        "searches_multi_category": int((cat_n > 1).sum()),
        "searches_multi_location": int((loc_n > 1).sum()),
        "share_multi_location": float((loc_n > 1).mean()),
        "searches_mixed_history": int((hist_n > 1).sum()),
    }


def listwise_pctr(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("search_id", sort=False)["pctr"]
    rank = grouped.rank(method="average", ascending=False)
    mean = grouped.transform("mean")
    std = grouped.transform("std").fillna(1.0).replace(0, 1.0)
    return pd.DataFrame(
        {
            "pctr_rank": rank.to_numpy(),
            "pctr_z": ((frame["pctr"] - mean) / std).to_numpy(),
        }
    )


def segments_for(frame: pd.DataFrame, positive_only: bool) -> pd.Series:
    history = frame["user_history_present"].eq(1)
    hours = frame.groupby("search_id", sort=False)[
        "user_logcat_hours_since_view"
    ].transform("median")
    label = np.select(
        [history & hours.notna() & hours.le(24), history],
        ["recent", "history"],
        default="no_history",
    )
    part = frame[["search_id"]].copy()
    part["segment"] = label
    if positive_only:
        keep = set(frame.loc[frame["target"].gt(0), "search_id"])
        part = part.loc[part["search_id"].isin(keep)]
    per_search = part.groupby("search_id", sort=False)["segment"].first()
    return per_search.value_counts()


def segment_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("d3_all", train.loc[train["day"].eq(3)], False),
        ("d3_positive", train.loc[train["day"].eq(3)], True),
        ("d4_all", train.loc[train["day"].eq(4)], False),
        ("d4_positive", train.loc[train["day"].eq(4)], True),
        ("d0_4_all", train, False),
        ("test_all", test, False),
    ]
    for day, part in test.groupby("day"):
        specs.append((f"test_d{int(day)}", part, False))
    for name, frame, positive in specs:
        counts = segments_for(frame, positive)
        total = int(counts.sum())
        row = {"slice": name, "searches": total}
        for key in ("no_history", "history", "recent"):
            row[key] = int(counts.get(key, 0))
            row[f"share_{key}"] = float(counts.get(key, 0) / total) if total else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def text_lengths(path: Path) -> pd.DataFrame:
    days: list[np.ndarray] = []
    query_len: list[np.ndarray] = []
    title_len: list[np.ndarray] = []
    query_na: list[np.ndarray] = []
    title_na: list[np.ndarray] = []
    for chunk in pd.read_csv(
        path,
        usecols=["day", "query", "title"],
        chunksize=400_000,
        low_memory=False,
    ):
        days.append(chunk["day"].to_numpy())
        query_na.append(chunk["query"].isna().to_numpy())
        title_na.append(chunk["title"].isna().to_numpy())
        query_len.append(
            chunk["query"].fillna("").astype(str).str.len().to_numpy(np.int32)
        )
        title_len.append(
            chunk["title"].fillna("").astype(str).str.len().to_numpy(np.int32)
        )
    day = np.concatenate(days)
    arrays = {
        "query_len": np.concatenate(query_len).astype(np.float64),
        "title_len": np.concatenate(title_len).astype(np.float64),
        "query_na": np.concatenate(query_na),
        "title_na": np.concatenate(title_na),
    }
    masks = {
        "all": np.ones(len(day), dtype=bool),
        "d3": day == 3,
        "d4": day == 4,
        "d8_12": day >= 8,
    }
    if path.name.startswith("train"):
        masks = {"d0_4": masks["all"], "d3": masks["d3"], "d4": masks["d4"]}
    else:
        masks = {"d8_12": masks["all"]}
    rows = []
    for name, mask in masks.items():
        for feature in ("query_len", "title_len"):
            values = arrays[feature][mask]
            rows.append(
                {
                    "feature": feature,
                    "period": name,
                    "na": float(arrays[feature.replace("_len", "_na")][mask].mean()),
                    **quantiles(values),
                }
            )
    return pd.DataFrame(rows)


def ce_by_day(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    logits = np.load(EXP20 / "artifacts" / "ce_logits.npy")
    meta = json.loads(
        (EXP20 / "artifacts" / "ce_meta.json").read_text(encoding="utf-8")
    )
    info = {
        "rows_match": int(len(logits) == len(train)),
        "logit_rows": len(logits),
        "train_rows": len(train),
        "first_search_ok": train["search_id"].iloc[0] == meta["first_search_id"],
        "first_item_ok": train["item_id"].iloc[0] == meta["first_item_id"],
        "last_search_ok": train["search_id"].iloc[-1] == meta["last_search_id"],
        "last_item_ok": train["item_id"].iloc[-1] == meta["last_item_id"],
        "finite": bool(np.isfinite(logits).all()),
    }
    rows = []
    day = train["day"].to_numpy()
    for value in sorted(np.unique(day)):
        part = logits[day == value]
        pct = np.quantile(part, QS)
        rows.append(
            {
                "day": int(value),
                "rows": len(part),
                "mean": float(part.mean()),
                "std": float(part.std()),
                "p05": float(pct[0]),
                "p25": float(pct[1]),
                "p50": float(pct[2]),
                "p75": float(pct[3]),
                "p95": float(pct[4]),
                "min": float(part.min()),
                "max": float(part.max()),
            }
        )
    return pd.DataFrame(rows), info


def integrity(frame: pd.DataFrame, name: str) -> dict:
    history = frame["user_history_present"].eq(1)
    no_history = frame["user_history_present"].eq(0)
    views = frame["user_views_7d"]
    item_views = frame["user_item_views_7d"]
    logcat = frame["user_logcat_views_7d"]
    item_hours = frame["user_item_hours_since_view"]
    return {
        "period": name,
        "history0_but_views": int((no_history & views.gt(0)).sum()),
        "history0_but_item_views": int((no_history & item_views.gt(0)).sum()),
        "history0_but_logcat_views": int((no_history & logcat.gt(0)).sum()),
        "history0_but_item_hours": int((no_history & item_hours.notna()).sum()),
        "history1_but_all_zero_views": int(
            (
                history
                & views.fillna(0).eq(0)
                & item_views.fillna(0).eq(0)
                & logcat.fillna(0).eq(0)
            ).sum()
        ),
        "item_hours_exact_zero": int(item_hours.eq(0).sum()),
        "logcat_hours_exact_zero": int(
            frame["user_logcat_hours_since_view"].eq(0).sum()
        ),
        "views_na": int(views.isna().sum()),
        "history_na": int(frame["user_history_present"].isna().sum()),
        "known0_history1": int((frame["user_known"].eq(0) & history).sum()),
        "known1_history0": int((frame["user_known"].eq(1) & no_history).sum()),
    }


def concentration(frame: pd.DataFrame, column: str, name: str) -> dict:
    share = frame[column].value_counts(normalize=True)
    out = {"period": name, "column": column, "n_ids": int(share.size)}
    for k in (1, 5, 10, 50):
        out[f"top{k}_row_share"] = float(share.head(k).sum())
    return out


def model_report(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    importance_rows = []
    split_rows = []
    probe = {}
    for split in ("A", "B"):
        path = EXP20 / "artifacts" / f"model_{split}_ce_list.txt"
        booster = lgb.Booster(model_file=str(path))
        names = booster.feature_name()
        gain = booster.feature_importance(importance_type="gain")
        splits = booster.feature_importance(importance_type="split")
        total_gain = float(gain.sum())
        for name, g, s in zip(names, gain, splits, strict=True):
            importance_rows.append(
                {
                    "split": split,
                    "feature": name,
                    "gain": float(g),
                    "gain_share": float(g / total_gain),
                    "splits": int(s),
                }
            )
        trees = booster.trees_to_dataframe()
        day_nodes = trees.loc[trees["split_feature"].eq("day"), "threshold"]
        split_rows.append(
            {
                "split": split,
                "day_splits": len(day_nodes),
                "day_threshold_min": float(day_nodes.min())
                if len(day_nodes)
                else np.nan,
                "day_threshold_max": float(day_nodes.max())
                if len(day_nodes)
                else np.nan,
                "best_iteration": int(booster.best_iteration or booster.num_trees()),
                "n_features": len(names),
            }
        )
        cats = booster.pandas_categorical
        probe[split] = categorical_probe(booster, names, cats, train, test)
    return pd.DataFrame(importance_rows), pd.DataFrame(split_rows), probe


def categorical_probe(booster, names, cats, train, test) -> dict:
    category_levels = list(cats[0])
    location_levels = list(cats[1])
    known_category = category_levels[0]
    known_location = location_levels[0]

    def one(location_id, category) -> pd.DataFrame:
        data = {name: [0.0] for name in names}
        data["pctr"] = [0.2]
        frame = pd.DataFrame(data)
        frame["category"] = pd.Categorical(
            pd.Series([category]).where(lambda s: s.isin(category_levels)),
            categories=category_levels,
        )
        frame["location_id"] = pd.Categorical(
            pd.Series([location_id]).where(lambda s: s.isin(location_levels)),
            categories=location_levels,
        )
        return frame[names]

    plain = one(known_location, known_category)
    plain["category"] = known_category
    plain["location_id"] = known_location
    try:
        booster.predict(plain[names])
        plain_error = None
    except ValueError as exc:
        plain_error = str(exc)

    scores = np.array(
        [
            booster.predict(one(known_location, known_category))[0],
            booster.predict(one(-1, known_category))[0],
            booster.predict(one(np.nan, known_category))[0],
            booster.predict(one(known_location, -1))[0],
            booster.predict(one(known_location, np.nan))[0],
        ]
    )

    def loc_code(value: object) -> int:
        series = pd.Series([value]).where(lambda s: s.isin(location_levels))
        return int(pd.Categorical(series, categories=location_levels).codes[0])

    loc_codes = {
        "known": loc_code(known_location),
        "unknown": loc_code(-1),
        "nan": loc_code(np.nan),
    }
    test_loc_unseen = ~test["location_id"].isin(location_levels)
    test_cat_unseen = ~test["category"].isin(category_levels)
    train_days = train["day"]
    return {
        "n_category": len(category_levels),
        "n_location": len(location_levels),
        "known_location_score": float(scores[0]),
        "unknown_location_score": float(scores[1]),
        "nan_location_score": float(scores[2]),
        "unknown_location_equals_nan": bool(np.isclose(scores[1], scores[2])),
        "unknown_category_score": float(scores[3]),
        "nan_category_score": float(scores[4]),
        "unknown_category_equals_nan": bool(np.isclose(scores[3], scores[4])),
        "location_codes": loc_codes,
        "plain_frame_error": plain_error,
        "test_location_unseen_rows": float(test_loc_unseen.mean()),
        "test_category_unseen_rows": float(test_cat_unseen.mean()),
        "day4_location_unseen_rows": float(
            (~train.loc[train_days.eq(4), "location_id"].isin(location_levels)).mean()
        ),
        "day3_location_unseen_rows": float(
            (~train.loc[train_days.eq(3), "location_id"].isin(location_levels)).mean()
        ),
    }


def submission_check(test: pd.DataFrame) -> dict:
    sample = pd.read_csv(
        DATA / "sample_submission.csv",
        dtype=ID_DTYPES,
    )
    keys = ["search_id", "item_id"]
    merged = test[keys].merge(sample, on=keys, how="left", validate="one_to_one")
    return {
        "test_rows": len(test),
        "sample_rows": len(sample),
        "sample_columns": list(sample.columns),
        "unmatched": int(merged["score"].isna().sum()) if "score" in merged else -1,
        "test_dup_pairs": int(test.duplicated(keys).sum()),
        "sample_dup_pairs": int(sample.duplicated(keys).sum()),
    }


def overlap(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    train_search = set(train["search_id"].unique())
    test_search = set(test["search_id"].unique())
    train_item = set(train["item_id"].unique())
    test_item = set(test["item_id"].unique())
    search_both = train_search & test_search
    item_both = train_item & test_item
    return {
        "train_searches": len(train_search),
        "test_searches": len(test_search),
        "search_overlap": len(search_both),
        "train_items": len(train_item),
        "test_items": len(test_item),
        "item_overlap": len(item_both),
        "test_items_seen_in_train": float(len(item_both) / len(test_item)),
    }


def main() -> None:
    header_train = pd.read_csv(DATA / "train.csv", nrows=0).columns.tolist()
    header_test = pd.read_csv(DATA / "test.csv", nrows=0).columns.tolist()
    train = load_frame(DATA / "train.csv", with_target=True)
    test = load_frame(DATA / "test.csv", with_target=False)
    periods = period_slices(train, test)

    print("numeric", flush=True)
    observed, viewed = numeric_tables(periods)
    observed.to_csv(ARTIFACTS / "numeric_observed.csv", index=False)
    viewed.to_csv(ARTIFACTS / "numeric_model_view.csv", index=False)
    exceed = range_exceedance(periods)
    exceed.to_csv(ARTIFACTS / "range_exceedance.csv", index=False)

    print("by day", flush=True)
    days = pd.concat([by_day(train, "train"), by_day(test, "test")], ignore_index=True)
    days.to_csv(ARTIFACTS / "by_day.csv", index=False)

    print("categoricals", flush=True)
    unknown = pd.DataFrame(
        unknown_report(train, test, "location_id")
        + unknown_report(train, test, "category")
    )
    unknown.to_csv(ARTIFACTS / "unknown_levels.csv", index=False)
    top_loc = frequency_shift(train, test, "location_id", 15)
    top_cat = frequency_shift(train, test, "category", 20)
    top_loc.to_csv(ARTIFACTS / "top_locations.csv", index=False)
    top_cat.to_csv(ARTIFACTS / "top_categories.csv", index=False)
    conc = pd.DataFrame(
        [
            concentration(frame, column, name)
            for name, frame in periods.items()
            for column in ("location_id", "category")
        ]
    )
    conc.to_csv(ARTIFACTS / "concentration.csv", index=False)

    print("within group", flush=True)
    cat_shift = compare_groups(train, test, "category", 1000, 500)
    loc_shift = compare_groups(train, test, "location_id", 500, 200)
    cat_shift.to_csv(ARTIFACTS / "category_shift.csv", index=False)
    loc_shift.to_csv(ARTIFACTS / "location_shift.csv", index=False)
    group_summary = [
        shift_summary(cat_shift, "category"),
        shift_summary(loc_shift, "location_id"),
    ]

    print("search", flush=True)
    search = pd.DataFrame(
        [search_stats(frame, name) for name, frame in periods.items()]
    )
    search.to_csv(ARTIFACTS / "search_size.csv", index=False)
    listwise_rows = []
    for name, frame in periods.items():
        stats = listwise_pctr(frame)
        for feature in stats.columns:
            values = stats[feature].to_numpy(dtype=np.float64)
            listwise_rows.append(
                {"feature": feature, "period": name, "miss": 0.0, **quantiles(values)}
            )
    listwise = pd.DataFrame(listwise_rows)
    listwise.to_csv(ARTIFACTS / "pctr_listwise.csv", index=False)

    print("segments", flush=True)
    segs = segment_table(train, test)
    segs.to_csv(ARTIFACTS / "segments.csv", index=False)

    print("ce and text", flush=True)
    ce, ce_info = ce_by_day(train)
    ce.to_csv(ARTIFACTS / "ce_by_day.csv", index=False)
    text = pd.concat(
        [text_lengths(DATA / "train.csv"), text_lengths(DATA / "test.csv")],
        ignore_index=True,
    )
    text.to_csv(ARTIFACTS / "text_lengths.csv", index=False)

    print("models", flush=True)
    importance, day_splits, probe = model_report(train, test)
    importance.to_csv(ARTIFACTS / "importance.csv", index=False)
    day_splits.to_csv(ARTIFACTS / "day_splits.csv", index=False)

    flags = pd.DataFrame([integrity(frame, name) for name, frame in periods.items()])
    flags.to_csv(ARTIFACTS / "integrity.csv", index=False)
    keys = overlap(train, test)
    sample = submission_check(test)
    binary = {name: rates(frame) for name, frame in periods.items()}

    summary = {
        "train_columns": header_train,
        "test_columns": header_test,
        "train_days": sorted(map(int, train["day"].unique())),
        "test_days": sorted(map(int, test["day"].unique())),
        "binary": binary,
        "ce_alignment": ce_info,
        "overlap": keys,
        "sample_submission": sample,
        "group_shift": group_summary,
        "categorical_probe": probe,
        "segment_ndcg_published": SEGMENT_NDCG,
        "ks_sample_cap": KS_N,
        "ks_seed": SEED,
    }
    (ARTIFACTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("saved", ARTIFACTS, flush=True)


if __name__ == "__main__":
    main()
