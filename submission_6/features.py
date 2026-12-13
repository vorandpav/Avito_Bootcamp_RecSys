"""Neighbor ranker features. Action labels are not read.

Columns are the pool stack plus the closest search that shares items.
The shift of logit(pCTR) uses every shared item except the current one.
Cross-encoder logits come from 00_score.py, one value per csv row.
"""

import gc
import itertools
import re
from array import array
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.data import load_test, load_train

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
CE_TRAIN = ARTIFACTS / "ce_train.npy"
CE_TEST = ARTIFACTS / "ce_test.npy"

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
CE_FEATURES = ["ce_logit", "ce_rank", "ce_z", "ce_gap", "ce_minmax"]
POOL = [
    "item_pool_logit",
    "item_pool_n",
    "item_pool_delta",
    "pair_pool_n",
    "pair_pool_delta",
    "title_pool_logit",
    "title_pool_n",
    "title_pool_delta",
    "pool_vs_list",
]
NEIGHBOR = ["neighbor_n", "neighbor_best", "neighbor_same", "neighbor_weighted"]
DROP_HOURS = ["user_item_hours_since_view", "user_logcat_hours_since_view"]
COLUMNS = [
    column
    for column in BASE_FEATURES + EXTRA_FEATURES + CE_FEATURES + POOL + NEIGHBOR
    if column not in DROP_HOURS
]
MAX_ITEM_SHOWS = 64
CATEGORICAL = ["category", "location_id"]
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
LABELED_DAYS = {0, 1, 2, 3, 4}

SEED = 2026
NUM_BOOST_ROUND = 3000
EARLY_STOPPING = 100
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_train(BASE_COLUMNS)
    test_columns = [column for column in BASE_COLUMNS if column != "target"]
    test = load_test(test_columns)
    return train, test


def logit(pctr: pd.Series) -> pd.Series:
    p = pctr.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def loo(
    frame: pd.DataFrame, keys: list[str], value: str
) -> tuple[pd.Series, pd.Series]:
    grouped = frame.groupby(keys, sort=False)[value]
    total = grouped.transform("sum")
    count = grouped.transform("count")
    others = count - 1
    mean = (total - frame[value]) / others.where(others > 0)
    return mean, others.astype("float64")


def add_pool(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Other impressions' pCTR. The current row is removed. Test pCTR is included."""

    def narrow(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "search_id": frame["search_id"].to_numpy(),
                "item_id": frame["item_id"].to_numpy(),
                "query": frame["query"].to_numpy(),
                "title": frame["title"].to_numpy(),
                "category": frame["category"].to_numpy(),
                "logit": logit(frame["pctr"]).to_numpy(),
            }
        )

    both = pd.concat([narrow(train), narrow(test)], ignore_index=True)
    both["item_pool_logit"], both["item_pool_n"] = loo(both, ["item_id"], "logit")
    both["item_pool_delta"] = both["logit"] - both["item_pool_logit"]
    pair_logit, both["pair_pool_n"] = loo(both, ["query", "item_id"], "logit")
    both["pair_pool_delta"] = both["logit"] - pair_logit
    title_logit, both["title_pool_n"] = loo(both, ["category", "title"], "logit")
    both["title_pool_logit"] = title_logit
    both["title_pool_delta"] = both["logit"] - title_logit
    list_mean = both.groupby("search_id", sort=False)["item_pool_logit"].transform(
        "mean"
    )
    both["pool_vs_list"] = both["item_pool_logit"] - list_mean
    n = len(train)
    train = train.copy()
    test = test.copy()
    for column in POOL:
        train[column] = both[column].iloc[:n].to_numpy()
        test[column] = both[column].iloc[n:].to_numpy()
    return train, test


def neighbor_columns(
    search: np.ndarray,
    item: np.ndarray,
    values: np.ndarray,
    day: np.ndarray,
    age: np.ndarray,
    n_search: int,
) -> np.ndarray:
    order = np.argsort(item, kind="mergesort")
    item_sorted = item[order]
    cuts = np.flatnonzero(np.diff(item_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(item)]
    left_parts = []
    right_parts = []
    diff_parts = []
    kept = []
    for start, end in zip(starts, ends, strict=True):
        n = end - start
        if n < 2 or n > MAX_ITEM_SHOWS:
            continue
        rows = order[start:end]
        kept.append(rows)
        left_s = search[rows]
        left_v = values[rows]
        ii, jj = np.triu_indices(n, 1)
        a = left_s[ii]
        b = left_s[jj]
        gap = left_v[ii] - left_v[jj]
        same = a != b
        a = a[same]
        b = b[same]
        gap = gap[same]
        swap = a > b
        a = a.copy()
        b = b.copy()
        gap = gap.copy()
        held = a[swap].copy()
        a[swap] = b[swap]
        b[swap] = held
        gap[swap] *= -1
        left_parts.append(a)
        right_parts.append(b)
        diff_parts.append(gap)
    width = len(search)
    if not left_parts:
        return np.full((width, 4), np.nan)
    left = np.concatenate(left_parts)
    right = np.concatenate(right_parts)
    diff = np.concatenate(diff_parts)
    key = left.astype(np.int64) * n_search + right
    order_key = np.argsort(key, kind="mergesort")
    key = key[order_key]
    diff = diff[order_key]
    change = np.flatnonzero(np.diff(key)) + 1
    k_starts = np.r_[0, change]
    k_ends = np.r_[change, len(key)]
    edge_n = {}
    edge_sum = {}
    for start, end in zip(k_starts, k_ends, strict=True):
        count = end - start
        if count < 2:
            continue
        edge_n[key[start]] = count
        edge_sum[key[start]] = float(diff[start:end].sum())
    print(f"overlap edges {len(edge_n)}", flush=True)
    del left, right, diff, key

    size = np.bincount(search, minlength=n_search)
    best = np.full(width, np.nan)
    best_q = np.full(width, -np.inf)
    same_best = np.full(width, np.nan)
    same_q = np.full(width, -np.inf)
    weight_sum = np.zeros(width, dtype=np.float64)
    weighted = np.zeros(width, dtype=np.float64)
    count_n = np.zeros(width, dtype=np.float64)
    for n_group, rows in enumerate(kept):
        if n_group and n_group % 5000 == 0:
            print(f"overlap groups {n_group}", flush=True)
        searches = search[rows]
        vals = values[rows]
        days = day[rows]
        ages = age[rows]
        n = len(rows)
        for i in range(n):
            for j in range(n):
                if i == j or searches[i] == searches[j]:
                    continue
                a = int(searches[i])
                b = int(searches[j])
                gap = float(vals[i] - vals[j])
                if a < b:
                    edge = a * n_search + b
                    sign = 1.0
                else:
                    edge = b * n_search + a
                    sign = -1.0
                count = edge_n.get(edge)
                if count is None:
                    continue
                shift = (edge_sum[edge] - sign * gap) / (count - 1)
                excess = sign * gap - shift
                share = (count - 1) / max(int(size[a]) + int(size[b]) - count - 1, 1)
                ai = float(ages[i])
                aj = float(ages[j])
                hours = 1e6 if np.isnan(ai) or np.isnan(aj) else abs(ai - aj) * 24.0
                same_day = days[i] == days[j]
                quality = (
                    share + (0.05 if same_day else 0.0) + 0.01 / (1.0 + hours / 12.0)
                )
                weight = (share + 0.01) ** 2 / (1.0 + hours / 48.0)
                row = rows[i]
                count_n[row] += 1
                weight_sum[row] += weight
                weighted[row] += weight * excess
                if quality > best_q[row]:
                    best_q[row] = quality
                    best[row] = excess
                if same_day and quality > same_q[row]:
                    same_q[row] = quality
                    same_best[row] = excess
    mean_w = np.divide(
        weighted, weight_sum, out=np.full(width, np.nan), where=weight_sum > 0
    )
    return np.column_stack([count_n, best, same_best, mean_w])


def add_neighbor(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closest overlapping search. Test pCTR is included. Labels are not read."""

    both = pd.concat(
        [
            train[["search_id", "item_id", "day", "pctr", "item_age_days"]],
            test[["search_id", "item_id", "day", "pctr", "item_age_days"]],
        ],
        ignore_index=True,
    )
    both["search_code"], _ = pd.factorize(both["search_id"], sort=False)
    both["item_code"], _ = pd.factorize(both["item_id"], sort=False)
    n_search = int(both["search_code"].max()) + 1
    print(f"neighbor rows {len(both)} searches {n_search}", flush=True)
    matrix = neighbor_columns(
        both["search_code"].to_numpy(),
        both["item_code"].to_numpy(),
        logit(both["pctr"]).to_numpy(),
        both["day"].to_numpy(),
        both["item_age_days"].to_numpy(dtype=np.float64),
        n_search,
    )
    n = len(train)
    train = train.copy()
    test = test.copy()
    for i, column in enumerate(NEIGHBOR):
        train[column] = matrix[:n, i]
        test[column] = matrix[n:, i]
    print(
        "neighbor coverage",
        float(np.isfinite(train["neighbor_best"]).mean()),
        flush=True,
    )
    return train, test


def attach_ce(frame: pd.DataFrame, npy_path: Path) -> pd.DataFrame:
    logits = np.load(npy_path)
    frame = frame.copy()
    frame["ce_logit"] = logits
    print(
        f"{npy_path.name} mean {float(logits.mean()):.3f} std {float(logits.std()):.3f}",
        flush=True,
    )
    return frame


def add_listwise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    grouped = frame.groupby("search_id", sort=False)
    frame["pctr_rank"] = grouped["pctr"].rank(method="average", ascending=False)
    frame["price_rank"] = grouped["price"].rank(method="average", ascending=True)
    pctr_mean = grouped["pctr"].transform("mean")
    pctr_std = grouped["pctr"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["pctr_z"] = (frame["pctr"] - pctr_mean) / pctr_std
    price_mean = grouped["price"].transform("mean")
    price_std = grouped["price"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["price_z"] = (frame["price"] - price_mean) / price_std
    return frame


def add_ce_listwise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    grouped = frame.groupby("search_id", sort=False)
    frame["ce_rank"] = grouped["ce_logit"].rank(method="average", ascending=False)
    mean = grouped["ce_logit"].transform("mean")
    std = grouped["ce_logit"].transform("std").fillna(1.0).replace(0, 1.0)
    frame["ce_z"] = (frame["ce_logit"] - mean) / std
    frame["ce_gap"] = grouped["ce_logit"].transform("max") - frame["ce_logit"]
    lo = grouped["ce_logit"].transform("min")
    span = (grouped["ce_logit"].transform("max") - lo).replace(0, np.nan)
    frame["ce_minmax"] = ((frame["ce_logit"] - lo) / span).fillna(0.5)
    return frame


def add_text(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    query = frame["query"].fillna("").astype(str).str.lower()
    title = frame["title"].fillna("").astype(str).str.lower()
    frame["query_len"] = query.str.len()
    frame["title_len"] = title.str.len()
    overlap = []
    for query_tokens, title_tokens in zip(
        query.str.split(), title.str.split(), strict=True
    ):
        query_set, title_set = set(query_tokens), set(title_tokens)
        overlap.append(len(query_set & title_set) / max(len(query_set), 1))
    frame["token_overlap"] = overlap
    query_40 = query.str.slice(0, 40)
    title_40 = title.str.slice(0, 40)
    frame["char_overlap"] = [
        len(set(left) & set(right)) / max(len(set(left) | set(right)), 1)
        for left, right in zip(query_40, title_40, strict=True)
    ]
    return frame


def base_transform(frame: pd.DataFrame) -> pd.DataFrame:
    frame = add_ce_listwise(frame)
    frame["price"] = np.log1p(frame["price"].clip(lower=0))
    for column in LOG_COLS:
        frame[column] = np.log1p(frame[column].fillna(0).clip(lower=0))
    frame = add_listwise(frame)
    frame = add_text(frame)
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


def parse_word(text: str) -> list[str]:
    return word_grams(word_tokens(text))


def cosine_feature(query_text, title_text, vocab, idf, parser, label):
    title_tf = tf_matrix(title_text, vocab, parser, f"{label} title")
    query_tf = tf_matrix(query_text, vocab, parser, f"{label} query")
    title_vec = l2_normalize(apply_idf(title_tf, idf))
    query_vec = l2_normalize(apply_idf(query_tf, idf))
    del title_tf, query_tf
    scores = row_dots(query_vec, title_vec)
    del title_vec, query_vec
    gc.collect()
    return np.nan_to_num(scores, nan=0.0)


def fit_retrieval(fit_title: pd.Series, min_df: int = MIN_DF) -> dict:
    started = perf_counter()
    fit_text = as_text(fit_title)
    n_docs = len(fit_text)
    print(f"retrieval fit on {n_docs} titles", flush=True)
    word_counts = document_freq(fit_text, word_grams, "word")
    word_vocab = vocab_from_df(word_counts, min_df)
    uni_terms = [term for term in word_vocab if " " not in term]
    uni_vocab = {term: i for i, term in enumerate(uni_terms)}
    lengths = title_lengths(fit_text)
    char_counts = document_freq(fit_text, char_grams, "char")
    char_vocab = vocab_from_df(char_counts, min_df)
    stats = {
        "n_train_titles": n_docs,
        "avg_title_tokens": float(lengths.mean()) if n_docs else 0.0,
        "word_vocab": word_vocab,
        "word_idf": smooth_idf(df_vector(word_counts, word_vocab), n_docs),
        "uni_vocab": uni_vocab,
        "uni_idf": bm25_idf(df_vector(word_counts, uni_vocab), n_docs),
        "char_vocab": char_vocab,
        "char_idf": smooth_idf(df_vector(char_counts, char_vocab), n_docs),
        "fit_seconds": perf_counter() - started,
    }
    del word_counts, char_counts
    gc.collect()
    print(
        f"retrieval vocab word {len(word_vocab)} char {len(char_vocab)} "
        f"in {stats['fit_seconds']:.0f}s",
        flush=True,
    )
    return stats


def apply_retrieval(
    query: pd.Series, title: pd.Series, stats: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query_text = as_text(query)
    title_text = as_text(title)
    word_scores = cosine_feature(
        query_text,
        title_text,
        stats["word_vocab"],
        stats["word_idf"],
        parse_word,
        "word",
    )
    title_uni = tf_matrix(title_text, stats["uni_vocab"], word_tokens, "bm25 title")
    query_uni = tf_matrix(query_text, stats["uni_vocab"], word_tokens, "bm25 query")
    title_bm25 = bm25_weights(
        title_uni,
        stats["uni_idf"],
        title_lengths(title_text),
        stats["avg_title_tokens"],
    )
    bm25_scores = np.nan_to_num(row_dots(query_uni, title_bm25), nan=0.0)
    del title_uni, query_uni, title_bm25
    gc.collect()
    char_scores = cosine_feature(
        query_text,
        title_text,
        stats["char_vocab"],
        stats["char_idf"],
        char_grams,
        "char",
    )
    return word_scores, bm25_scores, char_scores


def assign_retrieval(frame: pd.DataFrame, stats: dict) -> pd.DataFrame:
    word, bm25, char = apply_retrieval(frame["query"], frame["title"], stats)
    frame = frame.copy()
    frame["word_tfidf"] = word
    frame["bm25"] = bm25
    frame["char_tfidf"] = char
    return frame


def encode_categoricals(
    train: pd.DataFrame, other: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    other = other.copy()
    for column in CATEGORICAL:
        train[column] = train[column].astype("category")
        levels = train[column].cat.categories
        other[column] = pd.Categorical(
            other[column].where(other[column].isin(levels)), categories=levels
        )
    return train, other


def retrieval_and_categories(
    train: pd.DataFrame, other: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fitted = fit_retrieval(train["title"])
    print(f"retrieval apply train {len(train)}", flush=True)
    train = assign_retrieval(train, fitted)
    print(f"retrieval apply other {len(other)}", flush=True)
    other = assign_retrieval(other, fitted)
    del fitted
    gc.collect()
    return encode_categoricals(train, other)
