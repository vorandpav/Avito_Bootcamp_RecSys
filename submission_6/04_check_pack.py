"""Check submission-top10.txt against the packer's own ranking rules."""

import base64
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PACKED = ROOT / "submission-top10.txt"
SUBMISSION = ROOT / "submission.csv"
CANDIDATES = REPO / "data" / "test.csv"
KEYS = ["search_id", "item_id"]


def load_packer():
    path = REPO / "data" / "pack_submission.py"
    spec = importlib.util.spec_from_file_location("pack_submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    packer = load_packer()
    text = PACKED.read_text(encoding="ascii")
    lines = text.splitlines()
    types = {name: "string" for name in KEYS}
    keys = pd.read_csv(CANDIDATES, usecols=KEYS, dtype=types, keep_default_na=False)
    scores = pd.read_csv(
        SUBMISSION,
        dtype=types,
        keep_default_na=False,
        float_precision="round_trip",
    )
    aligned = packer.align_predictions(keys, scores)
    candidates = aligned.sort_values(KEYS)
    grouped = candidates.groupby("search_id", sort=False)
    candidates = candidates.copy()
    candidates["item_position"] = grouped.cumcount()
    sizes = grouped.size()
    fingerprint = packer.test_fingerprint(candidates)
    ranked = candidates.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    in_top = ranked.groupby("search_id", sort=False).cumcount().lt(packer.CUTOFF)
    top = ranked.loc[in_top]
    largest = int(sizes.max())
    code = packer.index_format(largest)
    expected = top["item_position"].to_numpy(dtype=packer.INDEX_DTYPES[code])

    header, file_id, payload = lines
    raw = zlib.decompress(base64.b64decode(payload))
    found = np.frombuffer(raw, dtype=packer.INDEX_DTYPES[code])
    order = top["score"].to_numpy()
    items = top["item_id"].to_numpy()
    score_ok = True
    tie_ok = True
    offset = 0
    for size in sizes.to_numpy():
        taken = min(packer.CUTOFF, int(size))
        block_scores = order[offset : offset + taken]
        block_items = items[offset : offset + taken]
        if np.any(block_scores[1:] > block_scores[:-1]):
            score_ok = False
        tied = block_scores[1:] == block_scores[:-1]
        if np.any(block_items[1:][tied] < block_items[:-1][tied]):
            tie_ok = False
        offset += taken

    report = {
        "packed": str(PACKED),
        "bytes": PACKED.stat().st_size,
        "lines": len(lines),
        "header_ok": header == packer.HEADER,
        "fingerprint_ok": file_id == fingerprint,
        "index_format": code,
        "largest_search": largest,
        "searches": int(sizes.size),
        "packed_items": int(found.size),
        "expected_items": int(expected.size),
        "indices_ok": bool(np.array_equal(found, expected)),
        "scores_non_increasing": score_ok,
        "ties_follow_item_id": tie_ok,
        "searches_match_test": int(sizes.size) == keys["search_id"].nunique(),
    }
    (ROOT / "artifacts" / "pack_check.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
