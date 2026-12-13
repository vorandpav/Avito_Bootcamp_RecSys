"""Zero-shot BGE reranker scores for the baseline top-50 of each validation search.

No fine-tuning. The score is the model logit; higher means more relevant.
"""

import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
TOP_K = 50
MAX_LENGTH = 192
BATCH = 64


def _score(
    model, tokenizer, queries: list[str], titles: list[str], device: str
) -> np.ndarray:
    scores = np.empty(len(queries), dtype=np.float32)
    started = perf_counter()
    for start in range(0, len(queries), BATCH):
        batch_q = queries[start : start + BATCH]
        batch_t = titles[start : start + BATCH]
        inputs = tokenizer(
            batch_q,
            batch_t,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits.view(-1).float().cpu().numpy()
        scores[start : start + len(batch_q)] = logits
        done = start + len(batch_q)
        if done % (BATCH * 50) == 0 or done == len(queries):
            rate = done / (perf_counter() - started)
            print(f"scored {done}/{len(queries)} ({rate:.0f} pairs/s)", flush=True)
    return scores


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model.to(device).eval()
    probe = _score(
        model,
        tokenizer,
        ["чехол для iphone 15", "чехол для iphone 15"],
        ["Apple iPhone 15 Pro Max 256GB", "велосипед горный"],
        device,
    )
    print(f"probe logits phone={probe[0]:.3f} bike={probe[1]:.3f}", flush=True)
    if not np.isfinite(probe).all():
        raise RuntimeError("cross-encoder probe returned a non-finite score")

    with (ARTIFACTS / "candidates.pkl").open("rb") as f:
        candidates = pickle.load(f)

    scored = {}
    started = perf_counter()
    for split, frame in candidates.items():
        top = frame.loc[frame["rank"] < TOP_K].copy()
        print(f"{split}: scoring {len(top)} pairs", flush=True)
        top["ce_score"] = _score(
            model,
            tokenizer,
            top["query"].tolist(),
            top["title"].tolist(),
            device,
        )
        keep = frame[["search_id", "item_id", "target", "pctr", "score", "rank"]].copy()
        keep = keep.merge(
            top[["search_id", "item_id", "ce_score"]],
            on=["search_id", "item_id"],
            how="left",
            validate="1:1",
        )
        scored[split] = keep
        print(
            f"{split}: ce mean {float(top['ce_score'].mean()):.3f} "
            f"std {float(top['ce_score'].std()):.3f}",
            flush=True,
        )
    with (ARTIFACTS / "scored.pkl").open("wb") as f:
        pickle.dump(
            {
                "model": MODEL_NAME,
                "seconds": perf_counter() - started,
                "splits": scored,
            },
            f,
        )
    print(f"saved {ARTIFACTS / 'scored.pkl'}")


if __name__ == "__main__":
    main()
