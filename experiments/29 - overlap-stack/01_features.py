"""Mean overlap and the closest overlapping search, on the same graph.

Labels are not read. Two searches are neighbors when they share at least
two items, and items shown more than 64 times are left out of the graph.
The shift uses every shared item except the current one.
"""

import gc
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
EXP25 = ROOT.parent / "25 - pctr-context" / "artifacts"
NEIGHBOR = ["neighbor_n", "neighbor_best", "neighbor_same", "neighbor_weighted"]
MEAN = ["overlap_n", "overlap_excess", "overlap_same_n", "overlap_same_excess"]
BOTH = NEIGHBOR + MEAN
MAX_ITEM_SHOWS = 64


def logit(pctr: pd.Series) -> np.ndarray:
    p = pctr.clip(1e-6, 1 - 1e-6).to_numpy(dtype=np.float64)
    return np.log(p / (1 - p))


def _self_check() -> None:
    search = np.array([0, 0, 1, 1])
    item = np.array([0, 1, 0, 1])
    values = np.array([1.0, 2.0, 0.0, 0.0])
    day = np.array([0, 0, 0, 0])
    age = np.array([1.0, 1.0, 1.0, 1.0])
    out = overlap_columns(search, item, values, day, age, n_search=2)
    if out[0, 0] != 1 or not np.isclose(out[0, 1], -1.0):
        raise RuntimeError(f"neighbor self-check failed: {out[0]}")
    if not np.isclose(out[0, 2], -1.0) or not np.isclose(out[0, 3], -1.0):
        raise RuntimeError(f"neighbor same-day check failed: {out[0]}")
    if out[0, 4] != 1 or not np.isclose(out[0, 5], -1.0):
        raise RuntimeError(f"mean overlap self-check failed: {out[0]}")
    print("stack self-check ok", flush=True)


def overlap_columns(
    search: np.ndarray,
    item: np.ndarray,
    values: np.ndarray,
    day: np.ndarray,
    age: np.ndarray,
    n_search: int,
) -> np.ndarray:
    order = np.argsort(item, kind="mergesort")
    item_sorted = item[order]
    cuts = np.flatnonzero(np.diff(item_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(item)]
    left_parts = []
    right_parts = []
    diff_parts = []
    kept = []
    for start, end in zip(starts, ends, strict=True):
        n = end - start
        if n < 2 or n > MAX_ITEM_SHOWS:
            continue
        rows = order[start:end]
        kept.append(rows)
        left_s = search[rows]
        left_v = values[rows]
        ii, jj = np.triu_indices(n, 1)
        a = left_s[ii]
        b = left_s[jj]
        gap = left_v[ii] - left_v[jj]
        same = a != b
        a = a[same]
        b = b[same]
        gap = gap[same]
        swap = a > b
        a = a.copy()
        b = b.copy()
        gap = gap.copy()
        held = a[swap].copy()
        a[swap] = b[swap]
        b[swap] = held
        gap[swap] *= -1
        left_parts.append(a)
        right_parts.append(b)
        diff_parts.append(gap)
    width = len(search)
    if not left_parts:
        return np.full((width, 8), np.nan)
    left = np.concatenate(left_parts)
    right = np.concatenate(right_parts)
    diff = np.concatenate(diff_parts)
    key = left.astype(np.int64) * n_search + right
    order_key = np.argsort(key, kind="mergesort")
    key = key[order_key]
    diff = diff[order_key]
    change = np.flatnonzero(np.diff(key)) + 1
    k_starts = np.r_[0, change]
    k_ends = np.r_[change, len(key)]
    edge_n = {}
    edge_sum = {}
    for start, end in zip(k_starts, k_ends, strict=True):
        count = end - start
        if count < 2:
            continue
        edge_n[key[start]] = count
        edge_sum[key[start]] = float(diff[start:end].sum())
    print(f"overlap edges {len(edge_n)}", flush=True)
    del left, right, diff, key

    size = np.bincount(search, minlength=n_search)
    best = np.full(width, np.nan)
    best_q = np.full(width, -np.inf)
    same_best = np.full(width, np.nan)
    same_q = np.full(width, -np.inf)
    weight_sum = np.zeros(width, dtype=np.float64)
    weighted = np.zeros(width, dtype=np.float64)
    count_n = np.zeros(width, dtype=np.float64)
    excess_sum = np.zeros(width, dtype=np.float64)
    same_sum = np.zeros(width, dtype=np.float64)
    same_n = np.zeros(width, dtype=np.float64)
    for n_group, rows in enumerate(kept):
        if n_group and n_group % 5000 == 0:
            print(f"overlap groups {n_group}", flush=True)
        searches = search[rows]
        vals = values[rows]
        days = day[rows]
        ages = age[rows]
        n = len(rows)
        for i in range(n):
            for j in range(n):
                if i == j or searches[i] == searches[j]:
                    continue
                a = int(searches[i])
                b = int(searches[j])
                gap = float(vals[i] - vals[j])
                if a < b:
                    edge = a * n_search + b
                    sign = 1.0
                else:
                    edge = b * n_search + a
                    sign = -1.0
                count = edge_n.get(edge)
                if count is None:
                    continue
                shift = (edge_sum[edge] - sign * gap) / (count - 1)
                excess = sign * gap - shift
                share = (count - 1) / max(int(size[a]) + int(size[b]) - count - 1, 1)
                ai = float(ages[i])
                aj = float(ages[j])
                hours = 1e6 if np.isnan(ai) or np.isnan(aj) else abs(ai - aj) * 24.0
                same_day = days[i] == days[j]
                quality = (
                    share + (0.05 if same_day else 0.0) + 0.01 / (1.0 + hours / 12.0)
                )
                weight = (share + 0.01) ** 2 / (1.0 + hours / 48.0)
                row = rows[i]
                count_n[row] += 1
                excess_sum[row] += excess
                weight_sum[row] += weight
                weighted[row] += weight * excess
                if same_day:
                    same_sum[row] += excess
                    same_n[row] += 1
                if quality > best_q[row]:
                    best_q[row] = quality
                    best[row] = excess
                if same_day and quality > same_q[row]:
                    same_q[row] = quality
                    same_best[row] = excess
    mean_w = np.divide(
        weighted, weight_sum, out=np.full(width, np.nan), where=weight_sum > 0
    )
    mean_ex = np.divide(
        excess_sum, count_n, out=np.full(width, np.nan), where=count_n > 0
    )
    mean_same = np.divide(
        same_sum, same_n, out=np.full(width, np.nan), where=same_n > 0
    )
    return np.column_stack(
        [count_n, best, same_best, mean_w, count_n, mean_ex, same_n, mean_same]
    )


def build_table() -> pd.DataFrame:
    columns = ["search_id", "item_id", "day", "pctr", "item_age_days"]
    train = load_train(columns)
    test = load_test(columns)
    train["source"] = "train"
    test["source"] = "test"
    both = pd.concat([train, test], ignore_index=True)
    del train, test
    both["search_code"], _ = pd.factorize(both["search_id"], sort=False)
    both["item_code"], _ = pd.factorize(both["item_id"], sort=False)
    n_search = int(both["search_code"].max()) + 1
    print(f"rows {len(both)} searches {n_search}", flush=True)
    matrix = overlap_columns(
        both["search_code"].to_numpy(),
        both["item_code"].to_numpy(),
        logit(both["pctr"]),
        both["day"].to_numpy(),
        both["item_age_days"].to_numpy(dtype=np.float64),
        n_search,
    )
    table = both[["search_id", "item_id", "source"]].copy()
    for i, name in enumerate(BOTH):
        table[name] = matrix[:, i]
    print("coverage", float(np.isfinite(table["neighbor_best"]).mean()), flush=True)
    return table


def attach(keys: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    merged = keys.merge(table, on=["search_id", "item_id"], how="left", validate="m:1")
    if len(merged) != len(keys):
        raise RuntimeError("neighbor keys did not match")
    return merged[BOTH].reset_index(drop=True)


def main() -> None:
    _self_check()
    table = build_table()
    train_table = table.loc[
        table["source"].eq("train"), ["search_id", "item_id", *BOTH]
    ]
    with (EXP25 / "ce_list.pkl").open("rb") as fh:
        base = pickle.load(fh)
    keys = {}
    for split, data in base["splits"].items():
        keys[split] = {
            "train": pd.DataFrame(
                {
                    "search_id": data["train_search_id"],
                    "item_id": data["train_item_id"],
                }
            ),
            "val": data["val_meta"][["search_id", "item_id"]],
        }
    del base
    gc.collect()
    with (EXP25 / "features.pkl").open("rb") as fh:
        pool = pickle.load(fh)
    pool_columns = pool["ce_list_columns"] + pool["pool_features"]
    out = {
        "pool_columns": pool_columns,
        "neighbor_features": NEIGHBOR,
        "mean_features": MEAN,
        "categorical": pool["categorical"],
        "splits": {},
    }
    for split, data in pool["splits"].items():
        out["splits"][split] = {
            "train_X": pd.concat(
                [
                    data["train_X"][pool_columns].reset_index(drop=True),
                    attach(keys[split]["train"], train_table),
                ],
                axis=1,
            ),
            "val_X": pd.concat(
                [
                    data["val_X"][pool_columns].reset_index(drop=True),
                    attach(keys[split]["val"], train_table),
                ],
                axis=1,
            ),
            "train_y": data["train_y"],
            "val_y": data["val_y"],
            "val_meta": data["val_meta"],
        }
        print(split, "rows", len(out["splits"][split]["train_X"]), flush=True)
    del pool, train_table
    with (ARTIFACTS / "features.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
