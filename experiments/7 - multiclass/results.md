# 7 - multiclass

## Идея

На признаках [6 - text-basic](../6%20-%20text-basic/results.md) пробуем явно разделить классы `target` {0, 1, 3}
вместо regression по сырому таргету. На inference скор = P(клик) + 3·P(контакт),
чтобы контакт весил сильнее в ранжировании.

## Этапы

- `01_features.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `02_dataset.py` — как в [6 - text-basic](../6%20-%20text-basic/results.md), отличается: label map 0→0, 1→1, 3→2 для multiclass.
- `03_model.py` — `objective=multiclass`, `num_class=3`, `metric=multi_logloss`,
  lr=0.05, early stopping=50.
- `04_eval.py` — как в [1 - baseline](../1%20-%20baseline/results.md), отличается: score = `proba[:,1] + 3*proba[:,2]`.

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 60 | 29.1 |
| B | 61 | 36.5 |

Обучение дольше regression при том же числе деревьев.

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27731 | 0.26206 | +0.01525 | [0.01072, 0.01997] |
| B | 0.27739 | 0.26356 | +0.01382 | [0.00988, 0.01772] |

Для сравнения, [6 - text-basic](../6%20-%20text-basic/results.md): A 0.27737 / B 0.27885.

## Вывод

**≈ [6 - text-basic](../6%20-%20text-basic/results.md) на A, хуже на B.** Multiclass не даёт стабильного выигрыша
и не проще regression. Приоритетом остаётся доработка фич/обучения, а не смена objective.