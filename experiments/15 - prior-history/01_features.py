"""Exp18 features plus sparse word TF-IDF, BM25 and char TF-IDF.

Vocabulary, document frequency and title-length stats are fit on the train
titles of each split. Validation is transform only. Target is not used.
"""

import gc
import itertools
import json
import pickle
import re
from array import array
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.data import load_train, temporal_split

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
MIN_DF = 2
BM25_K1 = 1.5
BM25_B = 0.75

BASE_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "day",
    "pctr_rank",
    "price_rank",
    "pctr_z",
    "price_z",
    "query_len",
    "title_len",
    "token_overlap",
    "char_overlap",
    "category",
    "location_id",
]
EXTRA_FEATURES = ["word_tfidf", "bm25", "char_tfidf"]
PRIOR_FEATURES = [
    "item_impressions_prior",
    "item_action_rate_prior",
    "item_contact_rate_prior",
    "item_mean_gain_prior",
    "query_impressions_prior",
    "query_action_rate_prior",
    "query_item_impressions_prior",
    "query_item_action_rate_prior",
    "query_item_contact_rate_prior",
]
CATEGORICAL = ["category", "location_id"]
FEATURES = BASE_FEATURES + EXTRA_FEATURES + PRIOR_FEATURES
ALPHA = 20.0
BASE_COLUMNS = [
    "search_id",
    "item_id",
    "target",
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "day",
    "category",
    "location_id",
    "query",
    "title",
]
LOG_COLS = [
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
]


def add_listwise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    g = frame.groupby("search_id", sort=False)
    frame["pctr_rank"] = g["pctr"].rank(method="average", ascending=False)
    frame["price_rank"] = g["price"].rank(method="average", ascending=True)
    pctr_mean = g["pctr"].transform("mean")
    pctr_std = g["pctr"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["pctr_z"] = (frame["pctr"] - pctr_mean) / pctr_std
    price_mean = g["price"].transform("mean")
    price_std = g["price"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["price_z"] = (frame["price"] - price_mean) / price_std
    return frame


def add_text(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    query = frame["query"].fillna("").astype(str).str.lower()
    title = frame["title"].fillna("").astype(str).str.lower()
    frame["query_len"] = query.str.len()
    frame["title_len"] = title.str.len()
    overlap = []
    for qt, tt in zip(query.str.split(), title.str.split(), strict=True):
        qs, ts = set(qt), set(tt)
        overlap.append(len(qs & ts) / max(len(qs), 1))
    frame["token_overlap"] = overlap
    q40 = query.str.slice(0, 40)
    t40 = title.str.slice(0, 40)
    frame["char_overlap"] = [
        len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
        for a, b in zip(q40, t40, strict=True)
    ]
    return frame


def as_text(series: pd.Series) -> np.ndarray:
    return series.fillna("").astype(str).str.lower().to_numpy()


def word_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def word_grams(tokens: list[str]) -> list[str]:
    grams = list(tokens)
    grams.extend(f"{left} {right}" for left, right in itertools.pairwise(tokens))
    return grams


def char_grams(text: str) -> list[str]:
    grams = []
    for n in (3, 4, 5):
        if len(text) < n:
            continue
        grams.extend(text[i : i + n] for i in range(len(text) - n + 1))
    return grams


def _audit(counts: Counter, min_df: int) -> dict[str, int]:
    one_total = one_kept = digit_total = digit_kept = 0
    for term, df in counts.items():
        if " " in term:
            continue
        if len(term) == 1:
            one_total += 1
            one_kept += int(df >= min_df)
        if term.isdigit():
            digit_total += 1
            digit_kept += int(df >= min_df)
    return {
        "one_char_total": one_total,
        "one_char_kept": one_kept,
        "digit_token_total": digit_total,
        "digit_token_kept": digit_kept,
    }


def document_freq(texts: np.ndarray, gram_fn, label: str) -> Counter:
    counts: Counter[str] = Counter()
    for i, text in enumerate(texts):
        if gram_fn is word_grams:
            seen = set(word_grams(word_tokens(text)))
        else:
            seen = set(char_grams(text))
        if seen:
            counts.update(seen)
        if i and i % 500_000 == 0:
            print(f"  {label} df {i}", flush=True)
    return counts


def vocab_from_df(counts: Counter, min_df: int) -> dict[str, int]:
    kept = [term for term, df in counts.items() if df >= min_df]
    return {term: i for i, term in enumerate(kept)}


def tf_matrix(
    texts: np.ndarray, vocab: dict[str, int], gram_fn, label: str
) -> csr_matrix:
    indptr = array("I", [0])
    indices = array("I")
    data = array("f")
    n_cols = len(vocab)
    for i, text in enumerate(texts):
        grams = gram_fn(text)
        row: dict[int, int] = {}
        for gram in grams:
            idx = vocab.get(gram)
            if idx is None:
                continue
            row[idx] = row.get(idx, 0) + 1
        for idx in sorted(row):
            indices.append(idx)
            data.append(row[idx])
        indptr.append(len(indices))
        if i and i % 500_000 == 0:
            print(f"  {label} tf {i}", flush=True)
    if n_cols == 0:
        return csr_matrix((len(texts), 0), dtype=np.float32)
    return csr_matrix(
        (
            np.frombuffer(data, dtype=np.float32).copy(),
            np.frombuffer(indices, dtype=np.uint32).astype(np.int32),
            np.frombuffer(indptr, dtype=np.uint32).astype(np.int32),
        ),
        shape=(len(texts), n_cols),
        dtype=np.float32,
    )


def apply_idf(tf: csr_matrix, idf: np.ndarray) -> csr_matrix:
    scored = tf.copy()
    if scored.nnz:
        scored.data *= idf[scored.indices]
    return scored


def l2_normalize(mat: csr_matrix) -> csr_matrix:
    squared = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
    norms = np.sqrt(squared)
    norms[norms == 0] = 1.0
    scaled = mat.copy()
    if scaled.nnz:
        scaled.data /= np.repeat(norms, np.diff(scaled.indptr)).astype(np.float32)
    return scaled


def row_dots(left: csr_matrix, right: csr_matrix) -> np.ndarray:
    return np.asarray(left.multiply(right).sum(axis=1), dtype=np.float64).ravel()


def title_lengths(texts: np.ndarray) -> np.ndarray:
    return np.fromiter(
        (len(word_tokens(text)) for text in texts), dtype=np.int32, count=len(texts)
    )


def bm25_weights(
    tf: csr_matrix, idf: np.ndarray, lengths: np.ndarray, avgdl: float
) -> csr_matrix:
    weights = tf.copy()
    if weights.nnz == 0 or avgdl == 0:
        return weights
    rows = np.repeat(np.arange(weights.shape[0]), np.diff(weights.indptr))
    tf_values = weights.data.astype(np.float64)
    normalizer = BM25_K1 * (1.0 - BM25_B + BM25_B * lengths[rows] / avgdl)
    weights.data = (
        idf[weights.indices] * tf_values * (BM25_K1 + 1.0) / (tf_values + normalizer)
    ).astype(np.float32)
    return weights


def smooth_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    return np.log((1.0 + n_docs) / (1.0 + df)) + 1.0


def bm25_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    return np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def df_vector(counts: Counter, vocab: dict[str, int]) -> np.ndarray:
    values = np.zeros(len(vocab), dtype=np.float64)
    for term, idx in vocab.items():
        values[idx] = counts[term]
    return values


def matrix_bytes(mat: csr_matrix) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def parse_word(text: str) -> list[str]:
    return word_grams(word_tokens(text))


def cosine_feature(
    query_text: np.ndarray,
    title_text: np.ndarray,
    vocab: dict[str, int],
    idf: np.ndarray,
    parser,
    label: str,
) -> tuple[np.ndarray, int]:
    title_tf = tf_matrix(title_text, vocab, parser, f"{label} title")
    query_tf = tf_matrix(query_text, vocab, parser, f"{label} query")
    peak = matrix_bytes(title_tf) + matrix_bytes(query_tf)
    title_vec = l2_normalize(apply_idf(title_tf, idf))
    query_vec = l2_normalize(apply_idf(query_tf, idf))
    del title_tf, query_tf
    scores = row_dots(query_vec, title_vec)
    del title_vec, query_vec
    gc.collect()
    return np.nan_to_num(scores, nan=0.0), peak


def fit_retrieval(fit_title: pd.Series, min_df: int = MIN_DF) -> dict:
    started = perf_counter()
    fit_text = as_text(fit_title)
    n_docs = len(fit_text)
    word_counts = document_freq(fit_text, word_grams, "word")
    word_audit = _audit(word_counts, min_df)
    word_vocab = vocab_from_df(word_counts, min_df)
    uni_terms = [term for term in word_vocab if " " not in term]
    uni_vocab = {term: i for i, term in enumerate(uni_terms)}
    lengths = title_lengths(fit_text)
    char_counts = document_freq(fit_text, char_grams, "char")
    char_vocab = vocab_from_df(char_counts, min_df)
    stats = {
        "min_df": min_df,
        "n_train_titles": n_docs,
        "avg_title_tokens": float(lengths.mean()) if n_docs else 0.0,
        "word_vocab": word_vocab,
        "word_idf": smooth_idf(df_vector(word_counts, word_vocab), n_docs),
        "uni_vocab": uni_vocab,
        "uni_idf": bm25_idf(df_vector(word_counts, uni_vocab), n_docs),
        "char_vocab": char_vocab,
        "char_idf": smooth_idf(df_vector(char_counts, char_vocab), n_docs),
        "word_audit": word_audit,
        "char_vocab_before_min_df": len(char_counts),
        "fit_seconds": perf_counter() - started,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
    }
    del word_counts, char_counts
    gc.collect()
    return stats


def apply_retrieval(
    query: pd.Series, title: pd.Series, stats: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    started = perf_counter()
    query_text = as_text(query)
    title_text = as_text(title)
    word_scores, word_bytes = cosine_feature(
        query_text,
        title_text,
        stats["word_vocab"],
        stats["word_idf"],
        parse_word,
        "word",
    )
    title_uni = tf_matrix(title_text, stats["uni_vocab"], word_tokens, "bm25 title")
    query_uni = tf_matrix(query_text, stats["uni_vocab"], word_tokens, "bm25 query")
    bm25_peak = matrix_bytes(title_uni) + matrix_bytes(query_uni)
    title_bm25 = bm25_weights(
        title_uni,
        stats["uni_idf"],
        title_lengths(title_text),
        stats["avg_title_tokens"],
    )
    bm25_scores = np.nan_to_num(row_dots(query_uni, title_bm25), nan=0.0)
    del title_uni, query_uni, title_bm25
    gc.collect()
    char_scores, char_bytes = cosine_feature(
        query_text,
        title_text,
        stats["char_vocab"],
        stats["char_idf"],
        char_grams,
        "char",
    )
    audit = stats["word_audit"]
    info = {
        "n_train_titles": stats["n_train_titles"],
        "min_df": stats["min_df"],
        "avg_title_tokens": stats["avg_title_tokens"],
        "word_vocab": len(stats["word_vocab"]),
        "word_unigram_vocab": len(stats["uni_vocab"]),
        "char_vocab": len(stats["char_vocab"]),
        "char_vocab_before_min_df": stats["char_vocab_before_min_df"],
        "word_one_char_total": audit["one_char_total"],
        "word_one_char_kept": audit["one_char_kept"],
        "word_digit_token_total": audit["digit_token_total"],
        "word_digit_token_kept": audit["digit_token_kept"],
        "word_matrix_bytes": word_bytes,
        "bm25_matrix_bytes": bm25_peak,
        "char_matrix_bytes": char_bytes,
        "fit_seconds": stats["fit_seconds"],
        "seconds": perf_counter() - started,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
    }
    return word_scores, bm25_scores, char_scores, info


def encode_categoricals(
    train: pd.DataFrame, val: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    val = val.copy()
    for col in CATEGORICAL:
        train[col] = train[col].astype("category")
        cats = train[col].cat.categories
        val[col] = pd.Categorical(val[col].where(val[col].isin(cats)), categories=cats)
    return train, val


def correlations(frame: pd.DataFrame) -> dict[str, float]:
    cols = ["word_tfidf", "bm25", "char_tfidf", "token_overlap", "char_overlap"]
    corr = frame[cols].corr(method="pearson")
    out = {}
    for feature in EXTRA_FEATURES:
        out[f"{feature}__token_overlap"] = float(corr.loc[feature, "token_overlap"])
        out[f"{feature}__char_overlap"] = float(corr.loc[feature, "char_overlap"])
    return out


def _self_check() -> None:
    titles = pd.Series(["bmw x5", "audi a4 a", "5 series", ""])
    queries = pd.Series(["bmw x5", "a", "5", ""])
    word, bm25, char, info = apply_retrieval(
        queries, titles, fit_retrieval(titles, min_df=1)
    )
    if word[0] < 0.99 or char[0] < 0.99 or bm25[0] <= 0:
        raise RuntimeError(f"identical pair failed: {word[0]} {bm25[0]} {char[0]}")
    if word[3] != 0 or bm25[3] != 0 or char[3] != 0:
        raise RuntimeError("empty query was not zero")
    if info["word_one_char_kept"] < 1 or info["word_digit_token_kept"] < 1:
        raise RuntimeError(f"single-char or digit token dropped: {info}")
    rare = pd.Series(["a b", "a c"])
    _, _, _, rare_info = apply_retrieval(
        pd.Series(["z a"]), pd.Series(["a b"]), fit_retrieval(rare, min_df=2)
    )
    if rare_info["word_vocab"] != 1:
        raise RuntimeError(f"min_df filter failed: {rare_info}")
    print("retrieval self-check ok", flush=True)


def _entity_prior(work: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = (
        work.groupby(keys + ["day"], sort=False)
        .agg(
            n=("target", "size"),
            actions=("action", "sum"),
            contacts=("contact", "sum"),
            gain=("target", "sum"),
        )
        .reset_index()
    )
    grouped = grouped.sort_values(keys + ["day"], kind="mergesort")
    bucket = grouped.groupby(keys, sort=False)
    for col in ("n", "actions", "contacts", "gain"):
        grouped[f"{col}_prior"] = bucket[col].cumsum() - grouped[col]
    return grouped


def _global_prior(work: pd.DataFrame) -> pd.DataFrame:
    by_day = work.groupby("day", sort=True).agg(
        n=("target", "size"),
        actions=("action", "sum"),
        contacts=("contact", "sum"),
        gain=("target", "sum"),
    )
    prior = by_day.cumsum().shift(1)
    prior["action_rate"] = prior["actions"] / prior["n"]
    prior["contact_rate"] = prior["contacts"] / prior["n"]
    prior["mean_gain"] = prior["gain"] / prior["n"]
    return prior


def _shrink(success: pd.Series, count: pd.Series, prior: pd.Series) -> pd.Series:
    return (success + ALPHA * prior) / (count + ALPHA)


def _attach_prior(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    keys: list[str],
    global_prior: pd.DataFrame,
    prefix: str,
    with_contact: bool,
    with_gain: bool,
) -> pd.DataFrame:
    stats = table.merge(
        global_prior[["action_rate", "contact_rate", "mean_gain"]],
        left_on="day",
        right_index=True,
        how="left",
    )
    stats[f"{prefix}_impressions_prior"] = stats["n_prior"]
    stats[f"{prefix}_action_rate_prior"] = _shrink(
        stats["actions_prior"], stats["n_prior"], stats["action_rate"]
    )
    keep = [f"{prefix}_impressions_prior", f"{prefix}_action_rate_prior"]
    if with_contact:
        stats[f"{prefix}_contact_rate_prior"] = _shrink(
            stats["contacts_prior"], stats["n_prior"], stats["contact_rate"]
        )
        keep.append(f"{prefix}_contact_rate_prior")
    if with_gain:
        stats[f"{prefix}_mean_gain_prior"] = _shrink(
            stats["gain_prior"], stats["n_prior"], stats["mean_gain"]
        )
        keep.append(f"{prefix}_mean_gain_prior")
    merged = frame[keys].merge(stats[keys + keep], on=keys, how="left")
    for col in keep:
        frame[col] = merged[col].to_numpy()
    return frame


def add_prior_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Stats for day d use only days strictly before d. Same-day rows are excluded."""
    work = pd.DataFrame(
        {
            "item_id": frame["item_id"].to_numpy(),
            "query_key": frame["query"].fillna("").astype(str).str.lower().to_numpy(),
            "day": frame["day"].to_numpy(),
            "target": frame["target"].to_numpy(),
        }
    )
    work["action"] = (work["target"] > 0).astype(np.int32)
    work["contact"] = (work["target"] == 3).astype(np.int32)
    global_prior = _global_prior(work)
    frame = _attach_prior(
        frame,
        _entity_prior(work, ["item_id"]),
        ["item_id", "day"],
        global_prior,
        "item",
        with_contact=True,
        with_gain=True,
    )
    frame["_query_key"] = work["query_key"].to_numpy()
    frame = _attach_prior(
        frame,
        _entity_prior(work, ["query_key"]).rename(columns={"query_key": "_query_key"}),
        ["_query_key", "day"],
        global_prior,
        "query",
        with_contact=False,
        with_gain=False,
    )
    frame = _attach_prior(
        frame,
        _entity_prior(work, ["query_key", "item_id"]).rename(
            columns={"query_key": "_query_key"}
        ),
        ["_query_key", "item_id", "day"],
        global_prior,
        "query_item",
        with_contact=True,
        with_gain=False,
    )
    return frame.drop(columns=["_query_key"])


def _check_prior() -> None:
    toy = pd.DataFrame(
        {
            "item_id": ["a", "a", "a"],
            "query": ["Q", "Q", "Q"],
            "day": [0, 0, 1],
            "target": [3, 0, 1],
        }
    )
    out = add_prior_history(toy)
    if (
        out.loc[0, "item_impressions_prior"] != 0
        or out.loc[1, "item_impressions_prior"] != 0
    ):
        raise RuntimeError("same-day rows leaked into history")
    if out.loc[2, "item_impressions_prior"] != 2:
        raise RuntimeError("prior count is not the earlier day")
    if not np.isnan(out.loc[0, "item_action_rate_prior"]):
        raise RuntimeError("day 0 rate should be unknown")
    expected = (1 + ALPHA * 0.5) / (2 + ALPHA)
    if abs(out.loc[2, "item_action_rate_prior"] - expected) > 1e-9:
        raise RuntimeError("smoothed action rate mismatch")
    if out.loc[2, "query_item_impressions_prior"] != 2:
        raise RuntimeError("query-item history mismatch")
    print("prior self-check ok", flush=True)


def main() -> None:
    _self_check()
    _check_prior()
    frame = load_train(BASE_COLUMNS)
    frame = add_prior_history(frame)
    coverage = {}
    for day, part in frame.groupby("day"):
        coverage[str(int(day))] = {
            "rows": len(part),
            "item_seen": float((part["item_impressions_prior"] > 0).mean()),
            "query_seen": float((part["query_impressions_prior"] > 0).mean()),
            "pair_seen": float((part["query_item_impressions_prior"] > 0).mean()),
        }
        print(
            f"day {int(day)}: item seen {coverage[str(int(day))]['item_seen']:.3f}, "
            f"query seen {coverage[str(int(day))]['query_seen']:.3f}, "
            f"pair seen {coverage[str(int(day))]['pair_seen']:.3f}",
            flush=True,
        )
    (ARTIFACTS / "prior_coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for col in LOG_COLS:
        frame[col] = np.log1p(frame[col].fillna(0).clip(lower=0))
    frame = add_listwise(frame)
    frame = add_text(frame)

    out = {
        "base_features": BASE_FEATURES,
        "extra_features": EXTRA_FEATURES,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "splits": {},
    }
    stats = {}
    for split in ("A", "B"):
        print(f"split {split}", flush=True)
        train, val = temporal_split(frame, split)
        fitted = fit_retrieval(train["title"])
        word, bm25, char, info = apply_retrieval(train["query"], train["title"], fitted)
        train["word_tfidf"] = word
        train["bm25"] = bm25
        train["char_tfidf"] = char
        info["train_corr"] = correlations(train)
        del word, bm25, char
        word, bm25, char, val_info = apply_retrieval(val["query"], val["title"], fitted)
        del fitted
        val["word_tfidf"] = word
        val["bm25"] = bm25
        val["char_tfidf"] = char
        info["val_seconds"] = val_info["seconds"]
        info["val_corr"] = correlations(val)
        info["seconds"] = info["fit_seconds"] + info["seconds"] + val_info["seconds"]
        del word, bm25, char
        gc.collect()
        train, val = encode_categoricals(train, val)
        out["splits"][split] = {
            "train_X": train[FEATURES].reset_index(drop=True),
            "val_X": val[FEATURES].reset_index(drop=True),
            "train_y": train["target"].to_numpy(),
            "val_y": val["target"].to_numpy(),
            "val_meta": val[["search_id", "item_id", "pctr", "target"]].reset_index(
                drop=True
            ),
            "train_search_id": train["search_id"].to_numpy(),
            "feature_seconds": info["seconds"],
        }
        stats[split] = info
        print(
            split,
            {k: info[k] for k in ("word_vocab", "char_vocab", "seconds")},
            flush=True,
        )

    with (ARTIFACTS / "features.pkl").open("wb") as f:
        pickle.dump(out, f)
    with (ARTIFACTS / "retrieval_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"saved {ARTIFACTS / 'features.pkl'}")


if __name__ == "__main__":
    main()
