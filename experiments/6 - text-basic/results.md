# 6 - text-basic

## Идея

После listwise из [4 - listwise-feats](../4%20-%20listwise-feats/results.md) проверяем простой текстовый сигнал query–title:
длины строк и перекрытие токенов/символов. Без TF-IDF и без дообучения — только
дешёвые эвристики поверх тех же числовых признаков.

## Этапы

- `01_features.py` — как в [4 - listwise-feats](../4%20-%20listwise-feats/results.md),
плюс чтение `query`/`title`; `query_len`, `title_len`, `token_overlap`
(доля общих токенов в query), `char_overlap` (Jaccard по первым 40 символам).
- `02_dataset.py` — идентичен [4 - listwise-feats](../4%20-%20listwise-feats/results.md).
- `03_model.py` — идентичен [4 - listwise-feats](../4%20-%20listwise-feats/results.md).
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 71 | 12.2 |
| B | 69 | 11.8 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27737 | 0.26206 | +0.01531 | [0.01176, 0.01944] |
| B | 0.27885 | 0.26356 | +0.01529 | [0.01187, 0.01868] |

Для сравнения, [4 - listwise-feats](../4%20-%20listwise-feats/results.md): A 0.27191 / B 0.27161 (+~0.006 к модели).

## Вывод

Крупный прирост относительно [4 - listwise-feats](../4%20-%20listwise-feats/results.md), интервал далеко от нуля. Текстовое совпадение  
query и title — сильный признак для ранжирования.