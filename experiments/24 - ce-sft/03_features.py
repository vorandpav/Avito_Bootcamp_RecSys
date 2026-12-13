"""ce_list features from experiment 20, with the fine-tuned logit beside the zero-shot one."""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np

from src.data import load_train, temporal_split

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
EXP20 = ROOT.parent / "20 - ce-feature"


def load_exp31():
    path = EXP20 / "01_features.py"
    spec = importlib.util.spec_from_file_location("exp31_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ce_block(features, frame, values):
    out = frame.copy()
    out["ce_logit"] = values
    if not np.isfinite(out["ce_logit"]).all():
        raise RuntimeError("ce logit has a non-finite value")
    return features.add_ce_listwise(out)


def main() -> None:
    features = load_exp31()
    columns = features.BASE_FEATURES + features.EXTRA_FEATURES + features.CE_FEATURES
    sft_names = [name.replace("ce_", "sft_") for name in features.CE_FEATURES]
    old = np.load(EXP20 / "artifacts" / "ce_logits.npy")
    frame = load_train(features.BASE_COLUMNS)
    if len(old) != len(frame):
        raise RuntimeError("zero-shot logits are not aligned")
    frame["_row"] = np.arange(len(frame))
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for column in features.LOG_COLS:
        frame[column] = np.log1p(frame[column].fillna(0).clip(lower=0))
    frame = features.add_listwise(frame)
    frame = features.add_text(frame)

    out = {
        "ce_list_columns": columns,
        "sft_columns": features.BASE_FEATURES + features.EXTRA_FEATURES + sft_names,
        "sft_names": sft_names,
        "categorical": features.CATEGORICAL,
        "splits": {},
    }
    for split in ("A", "B"):
        print(f"split {split}", flush=True)
        fresh = np.load(ARTIFACTS / f"logits_{split}.npy")
        if len(fresh) != len(frame):
            raise RuntimeError(f"split {split} logits are not aligned")
        train, val = temporal_split(frame, split)
        fitted = features.fit_retrieval(train["title"])
        blocks = []
        for part in (train, val):
            rows = part["_row"].to_numpy()
            base = ce_block(features, part, old[rows])
            tuned = ce_block(features, part, fresh[rows])
            renamed = tuned[features.CE_FEATURES].rename(
                columns={
                    old_name: new_name
                    for old_name, new_name in zip(
                        features.CE_FEATURES, sft_names, strict=True
                    )
                }
            )
            blocks.append(base.join(renamed))
        train, val = blocks
        word, bm25, char, info = features.apply_retrieval(
            train["query"], train["title"], fitted
        )
        train["word_tfidf"] = word
        train["bm25"] = bm25
        train["char_tfidf"] = char
        word, bm25, char, val_info = features.apply_retrieval(
            val["query"], val["title"], fitted
        )
        del fitted
        val["word_tfidf"] = word
        val["bm25"] = bm25
        val["char_tfidf"] = char
        train, val = features.encode_categoricals(train, val)
        kept = columns + sft_names
        corr = float(np.corrcoef(val["ce_logit"], val["sft_logit"])[0, 1])
        out["splits"][split] = {
            "train_X": train[kept].reset_index(drop=True),
            "val_X": val[kept].reset_index(drop=True),
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "val_meta": val[["search_id", "item_id", "pctr", "target"]].reset_index(
                drop=True
            ),
            "feature_seconds": info["seconds"] + val_info["seconds"],
            "logit_corr": corr,
        }
        print(split, "logit corr", round(corr, 4), flush=True)
        del train, val

    with (ARTIFACTS / "features.pkl").open("wb") as fh:
        pickle.dump(out, fh)
    (ARTIFACTS / "feature_report.json").write_text(
        json.dumps(
            {
                split: {"logit_corr": data["logit_corr"]}
                for split, data in out["splits"].items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
