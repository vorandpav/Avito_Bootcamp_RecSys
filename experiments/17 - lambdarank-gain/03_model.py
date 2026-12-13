"""LambdaRank on the exp25 all-three features.

Labels 0/1/3 become 0/1/2 with label_gain 0/1/3. Early stopping uses the
project raw-gain NDCG@10, not LightGBM's built-in NDCG.
"""

import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm.callback import EarlyStopException

from src.metric import ndcg_at_10

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SEED = 2026
NUM_BOOST_ROUND = 250
PATIENCE = 40
PARAMS = {
    "objective": "lambdarank",
    "label_gain": [0, 1, 3],
    "lambdarank_truncation_level": 10,
    "learning_rate": 0.02,
    "num_leaves": 31,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def ideal_dcg(meta: pd.DataFrame) -> pd.Series:
    ideal = meta.sort_values(
        ["search_id", "target"],
        ascending=[True, False],
        kind="mergesort",
    )
    ideal["_rank"] = ideal.groupby("search_id", sort=False).cumcount()
    top = ideal.loc[ideal["_rank"] < 10]
    gain = top["target"].to_numpy() / np.log2(top["_rank"].to_numpy() + 2)
    idcg = pd.Series(gain, index=top["search_id"].to_numpy()).groupby(level=0).sum()
    return idcg.loc[idcg > 0]


def fast_ndcg(meta: pd.DataFrame, scores: np.ndarray, idcg: pd.Series) -> float:
    frame = meta[["search_id", "item_id", "target"]].copy()
    frame["score"] = scores
    frame = frame.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    frame["_rank"] = frame.groupby("search_id", sort=False).cumcount()
    top = frame.loc[frame["_rank"] < 10]
    gain = top["target"].to_numpy() / np.log2(top["_rank"].to_numpy() + 2)
    dcg = pd.Series(gain, index=top["search_id"].to_numpy()).groupby(level=0).sum()
    return float((dcg.reindex(idcg.index).fillna(0) / idcg).mean())


def pack(frame: pd.DataFrame, y: np.ndarray, search_id: np.ndarray):
    order = np.argsort(search_id, kind="mergesort")
    frame = frame.iloc[order]
    y = y[order]
    search_id = search_id[order]
    label = np.zeros(len(y), dtype=np.int32)
    label[y == 1] = 1
    label[y == 3] = 2
    if not np.isin(y, [0, 1, 3]).all():
        raise RuntimeError("unexpected target value")
    cuts = np.flatnonzero(search_id[1:] != search_id[:-1]) + 1
    groups = np.diff(np.r_[0, cuts, len(search_id)])
    return frame, label, groups


def main() -> None:
    with (ARTIFACTS / "features.pkl").open("rb") as f:
        features = pickle.load(f)

    columns = features["base_features"] + features["extra_features"]
    log = {
        "params": PARAMS,
        "num_boost_round": NUM_BOOST_ROUND,
        "patience": PATIENCE,
        "columns": columns,
        "splits": {},
    }
    for split, data in features["splits"].items():
        train_X, label, groups = pack(
            data["train_X"][columns],
            np.asarray(data["train_y"]),
            np.asarray(data["train_search_id"]),
        )
        val_X = data["val_X"][columns]
        meta = data["val_meta"]
        idcg = ideal_dcg(meta)
        train_set = lgb.Dataset(
            train_X,
            label=label,
            group=groups,
            categorical_feature=features["categorical"],
            free_raw_data=False,
        )
        state = {"best": -1.0, "iteration": 1, "since": 0, "checked": False}

        def callback(env, state=state, val_X=val_X, meta=meta, idcg=idcg):
            scores = env.model.predict(val_X, num_iteration=env.iteration + 1)
            value = fast_ndcg(meta, scores, idcg)
            if not state["checked"]:
                official = ndcg_at_10(meta, scores)
                if abs(official - value) > 1e-8:
                    raise RuntimeError(f"fast NDCG {value} != official {official}")
                state["checked"] = True
                print(
                    f"fast NDCG matches official at iteration 1 ({value:.6f})",
                    flush=True,
                )
            iteration = env.iteration + 1
            if value > state["best"]:
                state["best"] = value
                state["iteration"] = iteration
                state["since"] = 0
            else:
                state["since"] += 1
            if iteration % 10 == 0 or state["since"] == 0:
                print(
                    f"iter {iteration}: ndcg {value:.6f} best {state['best']:.6f} "
                    f"@{state['iteration']}",
                    flush=True,
                )
            if state["since"] >= PATIENCE:
                raise EarlyStopException(state["iteration"] - 1, [])

        started = perf_counter()
        model = lgb.train(
            PARAMS,
            train_set,
            num_boost_round=NUM_BOOST_ROUND,
            callbacks=[callback],
        )
        seconds = perf_counter() - started
        model.save_model(
            str(ARTIFACTS / f"model_{split}.txt"),
            num_iteration=state["iteration"],
        )
        log["splits"][split] = {
            "best_iteration": int(state["iteration"]),
            "best_ndcg": state["best"],
            "training_seconds": seconds,
            "trees_trained": int(model.current_iteration()),
        }
        print(
            f"{split}: best_iteration={state['iteration']} ndcg={state['best']:.6f} "
            f"trained={model.current_iteration()} seconds={seconds:.1f}",
            flush=True,
        )

    (ARTIFACTS / "train_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(f"saved {ARTIFACTS / 'train_log.json'}")


if __name__ == "__main__":
    main()
