"""One epoch of graded RankNet on bge-reranker-v2-m3. Validation labels are not used.

Split A learns days 0–2. Split B learns days 0–3. Pairs stay inside one search_id.
"""

import json
import os
from pathlib import Path
from time import perf_counter

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from lora import apply_lora, lora_parameters, save_lora
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import DATA_DIR, ID_DTYPES, SPLIT_DAYS

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 192
PAIRS_PER_SEARCH = 8
PAIR_BATCH = 24
LR = 1e-4
SEED = 2026


def sample_pairs(
    frame: pd.DataFrame, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    query = frame["query"].fillna("").astype(str).to_numpy()
    title = frame["title"].fillna("").astype(str).to_numpy()
    target = frame["target"].to_numpy(dtype=np.int8)
    codes, _ = pd.factorize(frame["search_id"], sort=False)
    order = np.argsort(codes, kind="mergesort")
    codes = codes[order]
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(codes)]
    pos_i: list[np.ndarray] = []
    neg_i: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for start, end in zip(starts, ends, strict=True):
        idx = order[start:end]
        gains = target[idx]
        if gains.max() == gains.min():
            continue
        high, low = np.where(gains[:, None] > gains[None, :])
        if len(high) > PAIRS_PER_SEARCH:
            take = rng.choice(len(high), size=PAIRS_PER_SEARCH, replace=False)
            high, low = high[take], low[take]
        pos_i.append(idx[high])
        neg_i.append(idx[low])
        weights.append((gains[high] - gains[low]).astype(np.float32))
    pos = np.concatenate(pos_i)
    neg = np.concatenate(neg_i)
    return {
        "pos_query": query[pos],
        "pos_title": title[pos],
        "neg_query": query[neg],
        "neg_title": title[neg],
        "weight": np.concatenate(weights),
    }


def train_split(split: str, frame: pd.DataFrame) -> dict:
    train_days, _ = SPLIT_DAYS[split]
    part = frame.loc[frame["day"].isin(train_days)]
    rng = np.random.default_rng(SEED)
    pairs = sample_pairs(part, rng)
    n_pairs = len(pairs["weight"])
    weight_counts = {
        str(int(value)): int((pairs["weight"] == value).sum()) for value in (1, 2, 3)
    }
    print(f"split {split} pairs {n_pairs} weights {weight_counts}", flush=True)

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16
    )
    model.to("cuda").train()
    for param in model.parameters():
        param.requires_grad_(False)
    wrapped = apply_lora(model)
    params = lora_parameters(model)
    opt = torch.optim.AdamW(params, lr=LR)
    order = rng.permutation(n_pairs)
    started = perf_counter()
    seen = 0
    total_loss = 0.0
    for start in range(0, n_pairs, PAIR_BATCH):
        batch = order[start : start + PAIR_BATCH]
        queries = (
            pairs["pos_query"][batch].tolist() + pairs["neg_query"][batch].tolist()
        )
        titles = pairs["pos_title"][batch].tolist() + pairs["neg_title"][batch].tolist()
        encoded = tokenizer(
            queries,
            titles,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        opt.zero_grad(set_to_none=True)
        logits = model(**encoded).logits.view(-1).float()
        half = len(batch)
        per = F.softplus(-(logits[:half] - logits[half:]))
        weight = torch.as_tensor(pairs["weight"][batch], device="cuda")
        loss = (per * weight).sum() / weight.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        seen += half
        total_loss += float(loss.detach()) * half
        if seen % (PAIR_BATCH * 200) < PAIR_BATCH:
            rate = seen / (perf_counter() - started)
            print(
                f"  {split} {seen}/{n_pairs} loss {total_loss / seen:.4f} {rate:.0f} pairs/s",
                flush=True,
            )
    path = ARTIFACTS / f"lora_{split}.pt"
    save_lora(model, path)
    del model
    torch.cuda.empty_cache()
    return {
        "split": split,
        "train_days": sorted(train_days),
        "pairs": n_pairs,
        "weight_counts": weight_counts,
        "wrapped": wrapped,
        "seconds": perf_counter() - started,
        "mean_loss": total_loss / n_pairs,
        "path": path.name,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("SFT needs the GPU")
    frame = pd.read_csv(
        DATA_DIR / "train.csv",
        usecols=["search_id", "day", "target", "query", "title"],
        dtype=ID_DTYPES,
    )
    log = {
        "model": MODEL_NAME,
        "lr": LR,
        "rank": 8,
        "pairs_per_search": PAIRS_PER_SEARCH,
    }
    done = {
        "A": {
            "split": "A",
            "train_days": [0, 1, 2],
            "pairs": 149646,
            "weight_counts": {"1": 145658, "2": 143, "3": 3845},
            "wrapped": 72,
            "seconds": 932.6720942999964,
            "mean_loss": 0.6539428624239401,
            "path": "lora_A.pt",
        }
    }
    for split in ("A", "B"):
        path = ARTIFACTS / f"lora_{split}.pt"
        if path.exists():
            log[split] = done[split]
            print(f"split {split} reuse {path.name}", flush=True)
            continue
        log[split] = train_split(split, frame)
        print(log[split], flush=True)
    (ARTIFACTS / "sft_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"saved {ARTIFACTS / 'sft_log.json'}")


if __name__ == "__main__":
    main()
