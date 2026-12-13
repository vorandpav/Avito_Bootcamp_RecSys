# 8 - lambdarank-fixed

## Идея

В [5 - lambdarank](../5%20-%20lambdarank/results.md) LambdaRank с early stopping недоучился за 6–10 деревьев.
Здесь те же текстовые+listwise признаки, что в [6 - text-basic](../6%20-%20text-basic/results.md),
но objective = LambdaRank, **фиксированные 200 раундов** без early stopping.

## Этапы

- `01_features.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `02_dataset.py` — как в [5 - lambdarank](../5%20-%20lambdarank/results.md): сортировка train
по `search_id`, label map 0/1/2, `group` = размеры выдач.
- `03_model.py` — `objective=lambdarank`, `metric=ndcg`, `eval_at=[10]`, ровно 200 деревьев.
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md) (NDCG по сырому `target`).

## Лог обучения

| split | trees | training_seconds |
|-------|-------|------------------|
| A | 200 (fixed) | 16.7 |
| B | 200 (fixed) | 22.5 |

Early stopping не используется; best_iteration в `metrics.csv` = 200.

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.26786 | 0.26206 | +0.00580 | [-0.00002, 0.01195] |
| B | 0.27201 | 0.26356 | +0.00845 | [0.00307, 0.01433] |

Для сравнения, [6 - text-basic](../6%20-%20text-basic/results.md): A 0.27737 / B 0.27885.

## Вывод

**Хуже [6 - text-basic](../6%20-%20text-basic/results.md).** Даже с фиксированными 200 раундами ranker проигрывает regression  
на тех же фичах. LambdaRank в этой серии откладываем.