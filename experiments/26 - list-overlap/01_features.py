"""Shift of pCTR between searches that share items.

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
OVERLAP = ["overlap_n", "overlap_excess", "overlap_same_n", "overlap_same_excess"]
MAX_ITEM_SHOWS = 64


def logit(pctr: pd.Series) -> np.ndarray:
    p = pctr.clip(1e-6, 1 - 1e-6).to_numpy(dtype=np.float64)
    return np.log(p / (1 - p))


def _self_check() -> None:
    # Two searches share two items. The second item moves by 2, the first by 1.
    search = np.array([0, 0, 1, 1])
    item = np.array([0, 1, 0, 1])
    values = np.array([1.0, 2.0, 0.0, 0.0])
    day = np.array([0, 0, 0, 0])
    out = overlap_columns(search, item, values, day, n_search=2)
    if not np.isclose(out[0, 1], -1.0):
        raise RuntimeError(f"overlap self-check failed: {out[0]}")
    if out[0, 0] != 1:
        raise RuntimeError(f"overlap neighbor count failed: {out[0]}")
    print("overlap self-check ok", flush=True)


def overlap_columns(
    search: np.ndarray,
    item: np.ndarray,
    values: np.ndarray,
    day: np.ndarray,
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
    if not left_parts:
        return np.full((len(search), 4), np.nan)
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

    excess_sum = np.zeros(len(search), dtype=np.float64)
    excess_n = np.zeros(len(search), dtype=np.float64)
    same_sum = np.zeros(len(search), dtype=np.float64)
    same_n = np.zeros(len(search), dtype=np.float64)
    for n_group, rows in enumerate(kept):
        if n_group and n_group % 5000 == 0:
            print(f"overlap groups {n_group}", flush=True)
        searches = search[rows]
        vals = values[rows]
        days = day[rows]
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
                excess_sum[rows[i]] += excess
                excess_n[rows[i]] += 1
                if days[i] == days[j]:
                    same_sum[rows[i]] += excess
                    same_n[rows[i]] += 1
    excess = np.divide(
        excess_sum, excess_n, out=np.full(len(search), np.nan), where=excess_n > 0
    )
    same = np.divide(
        same_sum, same_n, out=np.full(len(search), np.nan), where=same_n > 0
    )
    return np.column_stack([excess_n, excess, same_n, same])


def build_table() -> pd.DataFrame:
    train = load_train(["search_id", "item_id", "day", "pctr"])
    test = load_test(["search_id", "item_id", "day", "pctr"])
    train["source"] = "train"
    test["source"] = "test"
    both = pd.concat([train, test], ignore_index=True)
    del train, test
    both["search_code"], _ = pd.factorize(both["search_id"], sort=False)
    both["item_code"], _ = pd.factorize(both["item_id"], sort=False)
    n_search = int(both["search_code"].max()) + 1
    print(f"rows {len(both)} searches {n_search}", flush=True)
    columns = overlap_columns(
        both["search_code"].to_numpy(),
        both["item_code"].to_numpy(),
        logit(both["pctr"]),
        both["day"].to_numpy(),
        n_search,
    )
    table = both[["search_id", "item_id", "source"]].copy()
    for i, name in enumerate(OVERLAP):
        table[name] = columns[:, i]
    print(
        "coverage",
        float(np.isfinite(table["overlap_excess"]).mean()),
        flush=True,
    )
    return table


def attach(keys: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    merged = keys.merge(table, on=["search_id", "item_id"], how="left", validate="m:1")
    if len(merged) != len(keys):
        raise RuntimeError("overlap keys did not match")
    return merged[OVERLAP].reset_index(drop=True)


def main() -> None:
    _self_check()
    table_path = ARTIFACTS / "overlap.pkl"
    if table_path.exists():
        with table_path.open("rb") as fh:
            table = pickle.load(fh)
        print(f"loaded {table_path}", flush=True)
    else:
        table = build_table()
        with table_path.open("wb") as fh:
            pickle.dump(table, fh)
        print(f"saved {table_path}", flush=True)
    train_table = table.loc[
        table["source"].eq("train"), ["search_id", "item_id", *OVERLAP]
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
        "overlap_features": OVERLAP,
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
