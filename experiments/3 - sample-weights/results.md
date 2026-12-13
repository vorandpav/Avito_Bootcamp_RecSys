# 3 - sample-weights

## Идея

В [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md) модель уже бьёт pCTR. Контакты (target=3) важнее кликов
в метрике — даём им больший sample weight при той же regression.

## Этапы

- `01_features.py` — идентичен [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).
- `02_dataset.py` — как в [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md), отличается: `weight = 1` при target=0, иначе `weight = target`
(клик→1, контакт→3).
- `03_model.py` — идентичен [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 25 | 4.5 |
| B | 27 | 5.8 |

Early stopping ещё раньше, чем в [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.26513 | 0.26206 | +0.00307 | [-0.00086, 0.00710] |
| B | 0.26970 | 0.26356 | +0.00614 | [0.00214, 0.00966] |

## Вывод

**Шаг слабее / неоднозначный относительно [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md).** На A delta ниже и интервал снова
задевает ноль; на B почти как в [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md). Веса по target для MSE-regression не
улучшили ранжирование стабильно — возможно, смещают fit в сторону редких
контактов и вредят общей сортировке. 
