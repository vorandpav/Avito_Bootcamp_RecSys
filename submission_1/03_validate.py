"""Join test scores onto sample_submission and check the keys."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = REPO / "data"
PREDICTIONS = ROOT / "artifacts" / "test_predictions.csv"
SUBMISSION = ROOT / "submission.csv"
KEYS = ["search_id", "item_id"]


def read_keys(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(
        path,
        usecols=columns,
        dtype={name: "string" for name in KEYS},
        keep_default_na=False,
    )


def key_diff(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, int]:
    merged = left[KEYS].merge(right[KEYS], on=KEYS, how="outer", indicator=True)
    return {
        "left_only": int((merged["_merge"] == "left_only").sum()),
        "right_only": int((merged["_merge"] == "right_only").sum()),
        "both": int((merged["_merge"] == "both").sum()),
    }


def pair_problems(frame: pd.DataFrame, name: str) -> dict:
    keys = frame[KEYS]
    empty = keys.eq("").any(axis=1) | keys.isna().any(axis=1)
    return {
        "file": name,
        "rows": len(frame),
        "unique_pairs": int(keys.drop_duplicates().shape[0]),
        "duplicate_pairs": int(keys.duplicated().sum()),
        "empty_ids": int(empty.sum()),
        "search_id_na": int(frame["search_id"].isna().sum()),
        "item_id_na": int(frame["item_id"].isna().sum()),
    }


def main() -> None:
    test = read_keys(DATA / "test.csv", KEYS)
    sample = read_keys(DATA / "sample_submission.csv", [*KEYS, "score"])
    predicted = pd.read_csv(
        PREDICTIONS,
        dtype={name: "string" for name in KEYS},
        keep_default_na=False,
        float_precision="round_trip",
    )
    scores = pd.to_numeric(predicted["score"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(scores)

    same_order = {
        "predictions_vs_test": bool(
            predicted["search_id"].equals(test["search_id"])
            and predicted["item_id"].equals(test["item_id"])
        ),
        "sample_vs_test": bool(
            sample["search_id"].equals(test["search_id"])
            and sample["item_id"].equals(test["item_id"])
        ),
    }
    key_counts = {
        "test_vs_predictions": key_diff(test, predicted),
        "test_vs_sample": key_diff(test, sample),
        "predictions_vs_sample": key_diff(predicted, sample),
    }
    keys_match = all(
        counts["left_only"] == 0 and counts["right_only"] == 0
        for counts in key_counts.values()
    )

    submission = sample[KEYS].merge(
        predicted.assign(score=scores),
        on=KEYS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    written = submission["score"].to_numpy(dtype=float)
    ready = keys_match and finite.all() and not submission["score"].isna().any()
    submission.to_csv(SUBMISSION, index=False)
    reread = pd.read_csv(
        SUBMISSION,
        dtype={name: "string" for name in KEYS},
        keep_default_na=False,
        float_precision="round_trip",
    )
    round_trip = bool(np.array_equal(reread["score"].to_numpy(dtype=float), written))
    reread_keys = bool(
        reread["search_id"].equals(sample["search_id"])
        and reread["item_id"].equals(sample["item_id"])
    )

    per_search = submission.groupby("search_id", sort=False)["score"]
    nunique = per_search.nunique()
    sizes = per_search.size()
    report = {
        "candidates": str(DATA / "test.csv"),
        "gz_present": (DATA / "test.csv.gz").exists(),
        "sample_submission": str(DATA / "sample_submission.csv"),
        "predictions": str(PREDICTIONS),
        "submission": str(SUBMISSION),
        "files": [
            pair_problems(test, "test.csv"),
            pair_problems(predicted, "test_predictions.csv"),
            pair_problems(sample, "sample_submission.csv"),
        ],
        "same_row_order": same_order,
        "key_set_differences": key_counts,
        "ids_equal_as_strings": bool(
            submission["search_id"].equals(sample["search_id"])
            and submission["item_id"].equals(sample["item_id"])
        ),
        "rows": len(submission),
        "searches": int(submission["search_id"].nunique()),
        "unique_pairs": int(submission[KEYS].drop_duplicates().shape[0]),
        "duplicate_pairs": int(submission.duplicated(KEYS).sum()),
        "nan_scores": int(np.isnan(written).sum()),
        "inf_scores": int(np.isinf(written).sum()),
        "score_min": float(written.min()),
        "score_max": float(written.max()),
        "score_mean": float(written.mean()),
        "score_std": float(written.std()),
        "searches_with_tied_scores": int((nunique < sizes).sum()),
        "one_score_per_pair": bool(
            len(submission) == submission[KEYS].drop_duplicates().shape[0] and ready
        ),
        "csv_round_trip_exact": round_trip,
        "reread_keys_match_sample": reread_keys,
        "search_id_len": [
            int(sample["search_id"].str.len().min()),
            int(sample["search_id"].str.len().max()),
        ],
        "item_id_len": [
            int(sample["item_id"].str.len().min()),
            int(sample["item_id"].str.len().max()),
        ],
        "ids_need_strip": int(
            (sample["search_id"].str.strip() != sample["search_id"]).sum()
            + (sample["item_id"].str.strip() != sample["item_id"]).sum()
        ),
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "validate.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
