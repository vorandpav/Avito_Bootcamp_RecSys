# 11 - text-slow-lr

## Идея

Признаки как в [6 - text-basic](../6%20-%20text-basic/results.md), `learning_rate=0.02`, до 3000 раундов, early stopping=100. Проверка slow lr
уже **с текстом**, до log1p на счётчиках.

## Этапы

- `01_features.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `02_dataset.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `03_model.py` — regression, `lr=0.02`, `num_boost_round=3000`, `early_stopping=100`.
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 212 | 21.8 |
| B | 202 | 27.8 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27790 | 0.26206 | +0.01584 | [0.01230, 0.01995] |
| B | 0.27921 | 0.26356 | +0.01565 | [0.01244, 0.01919] |

Для сравнения, [6 - text-basic](../6%20-%20text-basic/results.md): A 0.27737 / B 0.27885.

## Вывод

**Чуть лучше [6 - text-basic](../6%20-%20text-basic/results.md)**, особенно на A. Slow lr на текстовой базе работает;  
следующий логичный шаг — добавить log1p счётчиков.