# 4 - listwise-feats

## Идея

Возвращаемся к [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md) и добавляем признаки **внутри выдачи**: rank/z-score для pCTR и price.
Ранжирование сравнивает объявления в одном `search_id` — относительная позиция
часто полезнее абсолютных значений.

## Этапы

- `01_features.py` — как в [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md),
плюс `pctr_rank`, `price_rank`, `pctr_z`, `price_z` по `search_id`.
- `02_dataset.py` — идентичен [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).
- `03_model.py` — идентичен [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 54 | 7.0 |
| B | 62 | 9.4 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27191 | 0.26206 | +0.00985 | [0.00682, 0.01294] |
| B | 0.27161 | 0.26356 | +0.00805 | [0.00525, 0.01092] |

## Вывод

**Сильный шаг.** Заметно лучше [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md), интервал далеко от нуля на обоих сплитах.  
Listwise-контекст внутри выдачи — правильное направление; модель всё ещё  
regression, но фичи уже «ранжирующие».
