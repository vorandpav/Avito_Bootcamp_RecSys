# 9 - log-counts

## Идея

На базе [6 - text-basic](../6%20-%20text-basic/results.md) добавляем преобразования из [2 - logprice-earlystop](../2%20-%20logprice-earlystop/results.md): `log1p(price)` и
`log1p` на шести user count/hours/median колонках (с `fillna(0)` перед log).
Цель — сгладить хвосты без потери текстового сигнала.

## Этапы

- `01_features.py` — как в [6 - text-basic](../6%20-%20text-basic/results.md),
отличается: `price = log1p(price.clip(0))`, для `LOG_COLS` — `log1p(fillna(0))`,
затем те же listwise и text.
- `02_dataset.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `03_model.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 85 | 9.6 |
| B | 75 | 11.9 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27727 | 0.26206 | +0.01521 | [0.01148, 0.01960] |
| B | 0.27978 | 0.26356 | +0.01621 | [0.01290, 0.01946] |

Для сравнения, [6 - text-basic](../6%20-%20text-basic/results.md): A 0.27737 / B 0.27885.

## Вывод

**Лёгкий плюс на B, A ≈ [6 - text-basic](../6%20-%20text-basic/results.md).** Логарифмы счётчиков стоит держать в рецепте;  
особенно заметно на сплите B.