# 10 - cat-mean

## Идея

Leave-one-out среднее `target` по `category` и `location_id` поверх текстовых признаков из [6 - text-basic](../6%20-%20text-basic/results.md). На validation — среднее по всему train, без текущей строки.

## Этапы

- `01_features.py` — как в [6 - text-basic](../6%20-%20text-basic/results.md), плюс два leave-one-out признака.
- `02_dataset.py`, `03_model.py`, `04_eval.py` — как в [6 - text-basic](../6%20-%20text-basic/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 10 | 5.8 |
| B | 6 | 6.5 |

На split A первые деревья почти целиком уходят в `category_mean_target`, `pctr` не используется. Early stopping фиксирует эту короткую модель.

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.21722 | 0.26206 | -0.04484 | [-0.05158, -0.03757] |
| B | 0.22169 | 0.26356 | -0.04187 | [-0.04919, -0.03483] |

## Вывод

Хуже pCTR на обоих сплитах. Leave-one-out prior по категории перехватывает обучение и не даёт модели дойти до сильных признаков. Не используем.
