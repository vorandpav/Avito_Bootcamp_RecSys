"""Score every train row with the split's fine-tuned reranker."""

import json
import os
from pathlib import Path
from time import perf_counter

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from lora import load_lora
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import DATA_DIR, ID_DTYPES, SPLIT_DAYS

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 192
BATCH = 128
CHUNK = 100_000


def forward(model, tokenizer, queries: list[str], titles: list[str]) -> np.ndarray:
    if not queries:
        return np.empty(0, dtype=np.float32)
    try:
        encoded = tokenizer(
            queries,
            titles,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        with torch.inference_mode():
            return model(**encoded).logits.view(-1).float().cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(queries) == 1:
            raise
        mid = len(queries) // 2
        left = forward(model, tokenizer, queries[:mid], titles[:mid])
        right = forward(model, tokenizer, queries[mid:], titles[mid:])
        return np.concatenate([left, right])


def score_mask(model, tokenizer, days: set[int]) -> np.ndarray:
    reader = pd.read_csv(
        DATA_DIR / "train.csv",
        usecols=["search_id", "item_id", "day", "query", "title"],
        dtype=ID_DTYPES,
        chunksize=CHUNK,
    )
    parts = []
    seen = 0
    scored = 0
    started = perf_counter()
    first = last = None
    for chunk in reader:
        if first is None:
            first = (str(chunk["search_id"].iloc[0]), str(chunk["item_id"].iloc[0]))
        last = (str(chunk["search_id"].iloc[-1]), str(chunk["item_id"].iloc[-1]))
        values = np.full(len(chunk), np.nan, dtype=np.float32)
        mask = chunk["day"].isin(days).to_numpy()
        if mask.any():
            query = chunk["query"].fillna("").astype(str).to_numpy()
            title = chunk["title"].fillna("").astype(str).to_numpy()
            length = np.fromiter(
                (
                    len(q) + len(t)
                    for q, t in zip(query[mask], title[mask], strict=True)
                ),
                dtype=np.int32,
            )
            order = np.argsort(length, kind="mergesort")
            picked = np.flatnonzero(mask)
            out = np.empty(mask.sum(), dtype=np.float32)
            for start in range(0, len(order), BATCH):
                idx = order[start : start + BATCH]
                out[idx] = forward(
                    model,
                    tokenizer,
                    query[picked[idx]].tolist(),
                    title[picked[idx]].tolist(),
                )
            values[mask] = out
            scored += int(mask.sum())
        parts.append(values)
        seen += len(chunk)
        rate = scored / max(perf_counter() - started, 1e-6)
        print(f"scored {scored} of {seen} ({rate:.0f} pairs/s)", flush=True)
    logits = np.concatenate(parts)
    return logits, first, last, scored


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("scoring needs the GPU")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    meta = json.loads(
        (ROOT.parent / "20 - ce-feature" / "artifacts" / "ce_meta.json").read_text(
            encoding="utf-8"
        )
    )
    for split in ("A", "B"):
        train_days, val_days = SPLIT_DAYS[split]
        days = set(train_days) | set(val_days)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, dtype=torch.bfloat16
        )
        load_lora(model, ARTIFACTS / f"lora_{split}.pt")
        model.to("cuda").eval()
        logits, first, last, scored = score_mask(model, tokenizer, days)
        if first[0] != meta["first_search_id"] or first[1] != meta["first_item_id"]:
            raise RuntimeError("score alignment does not match train.csv head")
        if last[0] != meta["last_search_id"] or last[1] != meta["last_item_id"]:
            raise RuntimeError("score alignment does not match train.csv tail")
        if not np.isfinite(logits[np.isfinite(logits)]).all():
            raise RuntimeError("non-finite logit")
        np.save(ARTIFACTS / f"logits_{split}.npy", logits)
        print(f"split {split} saved {scored} finite of {len(logits)}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
