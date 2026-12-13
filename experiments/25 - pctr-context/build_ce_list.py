"""ce_list matrix from experiment 20, unchanged columns.

Rows stay aligned with search_id so pCTR context and text features
can be joined back onto the same order.
"""

import importlib.util
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np

from src.data import load_train, temporal_split
from src.metric import ndcg_at_10

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
EXP20 = ROOT.parent / "20 - ce-feature"
PUBLISHED = {"A": 0.28648, "B": 0.29098}
TOLERANCE = 0.001


def load_exp31():
    path = EXP20 / "01_features.py"
    spec = importlib.util.spec_from_file_location("exp31_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ce_list_columns(features) -> list[str]:
    return features.BASE_FEATURES + features.EXTRA_FEATURES + features.CE_FEATURES


def prepare(features):
    frame = load_train(features.BASE_COLUMNS)
    frame = features.attach_ce(frame)
    frame = features.add_ce_listwise(frame)
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for column in features.LOG_COLS:
        frame[column] = np.log1p(frame[column].fillna(0).clip(lower=0))
    frame = features.add_listwise(frame)
    frame = features.add_text(frame)
    return frame


def main() -> None:
    features = load_exp31()
    columns = ce_list_columns(features)
    with (EXP20 / "artifacts" / "train_log.json").open(encoding="utf-8") as fh:
        published_log = json.load(fh)
    frame = prepare(features)
    out = {
        "ce_list_columns": columns,
        "categorical": features.CATEGORICAL,
        "splits": {},
    }
    keys = ["search_id", "item_id"]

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
        train, val = features.encode_categoricals(train, val)
        iteration = published_log["variants"]["ce_list"]["splits"][split][
            "best_iteration"
        ]
        booster = lgb.Booster(
            model_file=str(EXP20 / "artifacts" / f"model_{split}_ce_list.txt")
        )
        published = float(
            ndcg_at_10(val, booster.predict(val[columns], num_iteration=iteration))
        )
        if abs(published - PUBLISHED[split]) > TOLERANCE:
            raise RuntimeError(
                f"split {split}: ce_list NDCG {published:.5f} != {PUBLISHED[split]}"
            )
        print(f"split {split} published ce_list {published:.5f}", flush=True)
        out["splits"][split] = {
            "train_X": train[columns].reset_index(drop=True),
            "val_X": val[columns].reset_index(drop=True),
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "train_search_id": train["search_id"].to_numpy(),
            "train_item_id": train["item_id"].to_numpy(),
            "train_day": train["day"].to_numpy(),
            "val_meta": val[keys + ["pctr", "target"]].reset_index(drop=True),
            "feature_seconds": info["seconds"] + val_info["seconds"],
            "published_ndcg": published,
            "published_iteration": iteration,
        }
        print(split, "rows", len(train), len(val), flush=True)
        del train, val, word, bm25, char

    with (ARTIFACTS / "ce_list.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    print(f"saved {ARTIFACTS / 'ce_list.pkl'}")


if __name__ == "__main__":
    main()
