# 12 - text-plus

## Идея

Текстовый скачок из [6 - text-basic](../6%20-%20text-basic/results.md) исчерпал простые overlap. Здесь те же базовые длины/overlap,
плюс «богатые» эвристики: подстрока query в title, отношение длин, доли цифр.
Без sparse retrieval и без log1p на user-счётчиках (как в [6 - text-basic](../6%20-%20text-basic/results.md) — только log price).

## Этапы

- `01_features.py` — как в [6 - text-basic](../6%20-%20text-basic/results.md),
  плюс `query_in_title`, `title_query_ratio`, `query_digit_share`, `title_digit_share`.
- `02_dataset.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `03_model.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 74 | 9.5 |
| B | 76 | 12.4 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27732 | 0.26206 | +0.01526 | [0.01167, 0.01910] |
| B | 0.28030 | 0.26356 | +0.01674 | [0.01342, 0.02064] |

Для сравнения, [6 - text-basic](../6%20-%20text-basic/results.md): A 0.27737 / B 0.27885.

## Вывод

**A ≈ [6 - text-basic](../6%20-%20text-basic/results.md), B заметно выше.** Дополнительные текстовые фичи нестабильны по сплитам;
их можно оставить в «богатом» рецепте, но финальный лучший стек ([13 - text-log-slow](../13%20-%20text-log-slow/results.md)) сознательно
вернулся к базовому тексту из [6 - text-basic](../6%20-%20text-basic/results.md) + log счётчиков + slow lr.