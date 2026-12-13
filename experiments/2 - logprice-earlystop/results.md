# 2 - logprice-earlystop

## Идея

[1 - baseline](../1%20-%20baseline/results.md) почти не бил pCTR и всегда доезжал до 300 деревьев. Здесь два простых
фикса обучения: `log1p(price)` и early stopping по validation MSE.

## Этапы

- `01_features.py` — как в [1 - baseline](../1%20-%20baseline/results.md),
отличается: `price = log1p(price)`.
- `02_dataset.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).
- `03_model.py` — как в [1 - baseline](../1%20-%20baseline/results.md) (`regression`), отличается: до 1000 раундов,
early stopping=50 по val.
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 52 | 6.4 |
| B | 47 | 7.7 |

Early stopping срабатывает рано (~50 деревьев) — [1 - baseline](../1%20-%20baseline/results.md) с 300 раундами
скорее всего **переучивался** под MSE.

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.26745 | 0.26206 | +0.00539 | [0.00075, 0.01006] |
| B | 0.26987 | 0.26356 | +0.00631 | [0.00274, 0.01005] |

## Вывод

**Хороший шаг.** Delta стабильно положительная, интервал выше нуля на обоих сплитах.  
Модель была переобучена по числу деревьев; log-price + early stopping дают  
уверенный прирост к pCTR.
