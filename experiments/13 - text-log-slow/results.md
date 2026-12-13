# 13 - text-log-slow

## Идея

Собрать рабочую комбинацию из серии: **базовый текст [6 - text-basic](../6%20-%20text-basic/results.md)**,  
**log1p** на price и user count/hours как в [9 - log-counts](../9%20-%20log-counts/results.md),
**slow lr** как в [11 - text-slow-lr](../11%20-%20text-slow-lr/results.md).

## Этапы

- `01_features.py` — признаки и text как в [6 - text-basic](../6%20-%20text-basic/results.md),
плюс `log1p` на `LOG_COLS` как в [9 - log-counts](../9%20-%20log-counts/results.md).
- `02_dataset.py` — идентичен [6 - text-basic](../6%20-%20text-basic/results.md).
- `03_model.py` — regression, `lr=0.02`, `num_boost_round=3000`, `early_stopping=100`.
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 208 | 21.5 |
| B | 190 | 26.6 |

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.27766 | 0.26206 | +0.01560 | [0.01193, 0.01968] |
| B | 0.28078 | 0.26356 | +0.01721 | [0.01393, 0.02082] |

Лучший средний уровень в текстовой ветке на момент прогона.

## Вывод

**Сильный стабильный шаг** — лучший компромисс текст + логи + slow lr.