"""Score the cross-encoder and fit the ce_list tree inside this folder.

BAAI/bge-reranker-v2-m3, max length 192, not fit on this dataset.
One logit per row of train.csv and of test.csv, same order as the CSV.
The tree is L2 on days 0-3 with early stopping on day 4.
"""

import json
from pathlib import Path
from time import perf_counter

import features
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import DATA_DIR, ID_DTYPES

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 192
BATCH = 256
CHUNK = 100_000
SEED = 2026
NUM_BOOST_ROUND = 3000
EARLY_STOPPING = 100
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def _forward(model, tokenizer, queries: list[str], titles: list[str], device: str):
    inputs = tokenizer(
        queries,
        titles,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        return model(**inputs).logits.view(-1).float().cpu().numpy()


def _score_chunk(model, tokenizer, query, title, device: str) -> np.ndarray:
    length = np.fromiter(
        (len(q) + len(t) for q, t in zip(query, title, strict=True)), dtype=np.int32
    )
    order = np.argsort(length, kind="mergesort")
    scored = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(order), BATCH):
        idx = order[start : start + BATCH]
        scored[idx] = _forward(
            model,
            tokenizer,
            query[idx].tolist(),
            title[idx].tolist(),
            device,
        )
    return scored


def score_csv(model, tokenizer, csv_name: str, out_name: str, device: str) -> None:
    reader = pd.read_csv(
        DATA_DIR / csv_name,
        usecols=["search_id", "item_id", "query", "title"],
        dtype=ID_DTYPES,
        chunksize=CHUNK,
    )
    parts: list[np.ndarray] = []
    first_search = first_item = last_search = last_item = None
    seen = 0
    started = perf_counter()
    for chunk in reader:
        query = chunk["query"].fillna("").astype(str).to_numpy()
        title = chunk["title"].fillna("").astype(str).to_numpy()
        if first_search is None:
            first_search = str(chunk["search_id"].iloc[0])
            first_item = str(chunk["item_id"].iloc[0])
        last_search = str(chunk["search_id"].iloc[-1])
        last_item = str(chunk["item_id"].iloc[-1])
        parts.append(_score_chunk(model, tokenizer, query, title, device))
        seen += len(chunk)
        rate = seen / (perf_counter() - started)
        print(f"{csv_name} {seen} ({rate:.0f} pairs/s)", flush=True)

    logits = np.concatenate(parts)
    ARTIFACTS.mkdir(exist_ok=True)
    np.save(ARTIFACTS / out_name, logits)
    meta = {
        "model": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "rows": len(logits),
        "seconds": perf_counter() - started,
        "first_search_id": first_search,
        "first_item_id": first_item,
        "last_search_id": last_search,
        "last_item_id": last_item,
        "mean": float(logits.mean()),
        "std": float(logits.std()),
        "source": csv_name,
    }
    meta_name = out_name.replace(".npy", "_meta.json")
    (ARTIFACTS / meta_name).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved {out_name} {meta}", flush=True)


def score_logits() -> None:
    device = "cuda"
    print(f"device {device} batch {BATCH}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    )
    model.to(device).eval()
    score_csv(model, tokenizer, "train.csv", "ce_train.npy", device)
    score_csv(model, tokenizer, "test.csv", "ce_test.npy", device)
    del model
    torch.cuda.empty_cache()


def train_tree() -> None:
    train, test = features.load_raw()
    del test
    train = features.attach_ce(train, features.CE_TRAIN)
    print("row features", flush=True)
    train = features.base_transform(train)
    fit_rows = train.loc[train["day"].le(3)].copy()
    val_rows = train.loc[train["day"].eq(4)].copy()
    del train
    print(f"split rows {len(fit_rows)} {len(val_rows)}", flush=True)
    fit_rows, val_rows = features.retrieval_and_categories(fit_rows, val_rows)
    train_set = lgb.Dataset(
        fit_rows[features.COLUMNS],
        label=fit_rows["target"].to_numpy(),
        categorical_feature=features.CATEGORICAL,
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        val_rows[features.COLUMNS],
        label=val_rows["target"].to_numpy(),
        reference=train_set,
        free_raw_data=False,
    )
    started = perf_counter()
    model = lgb.train(
        PARAMS,
        train_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    rounds = int(model.best_iteration)
    ARTIFACTS.mkdir(exist_ok=True)
    model.save_model(str(ARTIFACTS / "model.txt"))
    print(
        json.dumps(
            {
                "trees": rounds,
                "seconds": perf_counter() - started,
                "model": "model.txt",
            }
        ),
        flush=True,
    )


def main() -> None:
    score_logits()
    train_tree()


if __name__ == "__main__":
    main()
