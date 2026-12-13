"""Zero-shot BGE logits for every train row. Same model and max length as experiment 19."""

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
ARTIFACTS.mkdir(exist_ok=True)
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 192
BATCH = 256
CHUNK = 100_000


def _forward(
    model, tokenizer, queries: list[str], titles: list[str], device: str
) -> np.ndarray:
    if not queries:
        return np.empty(0, dtype=np.float32)
    try:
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
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(queries) == 1:
            raise
        mid = len(queries) // 2
        left = _forward(model, tokenizer, queries[:mid], titles[:mid], device)
        right = _forward(model, tokenizer, queries[mid:], titles[mid:], device)
        return np.concatenate([left, right])


def _score_chunk(
    model, tokenizer, query: np.ndarray, title: np.ndarray, device: str
) -> np.ndarray:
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


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("cross-encoder scoring needs the GPU")
    print(f"device {device} batch {BATCH}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    )
    model.to(device).eval()
    probe = _forward(
        model,
        tokenizer,
        ["чехол для iphone 15", "чехол для iphone 15"],
        ["Apple iPhone 15 Pro Max 256GB", "велосипед горный"],
        device,
    )
    print(f"probe logits phone={probe[0]:.3f} bike={probe[1]:.3f}", flush=True)
    if not np.isfinite(probe).all() or probe[0] <= probe[1]:
        raise RuntimeError(f"probe failed: {probe}")

    reader = pd.read_csv(
        DATA_DIR / "train.csv",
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
        print(f"scored {seen} ({rate:.0f} pairs/s)", flush=True)

    logits = np.concatenate(parts)
    if not np.isfinite(logits).all():
        raise RuntimeError("non-finite cross-encoder logit")
    np.save(ARTIFACTS / "ce_logits.npy", logits)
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
    }
    (ARTIFACTS / "ce_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'ce_logits.npy'} {meta}", flush=True)


if __name__ == "__main__":
    main()
