"""Zero-shot BGE logits, one value per train row and per test row.

BAAI/bge-reranker-v2-m3, max length 192, not fit on this dataset.
Writes artifacts/ce_train.npy and artifacts/ce_test.npy in CSV order.
"""

import json
from pathlib import Path
from time import perf_counter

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


def main() -> None:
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


if __name__ == "__main__":
    main()
