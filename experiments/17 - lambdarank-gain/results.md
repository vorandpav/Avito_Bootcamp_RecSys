# 17 - lambdarank-gain

## Идея

Вернуться к LambdaRank на текущих сильных признаках ([14 - sparse-text](../14%20-%20sparse-text/results.md), все три retrieval-признака), а не на стеке [5 - lambdarank](../5%20-%20lambdarank/results.md) и [8 - lambdarank-fixed](../8%20-%20lambdarank-fixed/results.md). Early stopping — по проектному raw-gain NDCG@10, не по NDCG LightGBM. Группы без положительного target по-прежнему не входят в эту метрику.

## Этапы

- `01_features.py` — идентичен [14 - sparse-text](../14%20-%20sparse-text/results.md).
- `02_dataset.py` — как в [14 - sparse-text](../14%20-%20sparse-text/results.md).
- `03_model.py` — LambdaRank. Метки `0→0`, `1→1`, `3→2`, `label_gain = [0, 1, 3]`, `lambdarank_truncation_level = 10`. Train отсортирован по `search_id`, группы непрерывные. Остальные параметры как у регрессии [14 - sparse-text](../14%20-%20sparse-text/results.md): lr 0.02, 31 лист, `lambda_l2 = 1`, seed 2026. До 250 деревьев, patience 40 по нашему NDCG.
- `04_eval.py` — тот же NDCG на сохранённой лучшей итерации, paired delta к варианту со всеми тремя retrieval-признаками из [14 - sparse-text](../14%20-%20sparse-text/results.md), bootstrap 2000.

На первой итерации быстрый NDCG совпал с `src.metric.ndcg_at_10` (разница меньше 1e-8) на обоих сплитах.

## Лог обучения

A: лучшая итерация 42, NDCG 0.27396, 110 с. После пика ещё 40 деревьев, к итерации 80 метрика упала до 0.270.

B: лучшая итерация 66, NDCG 0.27501, 159 с. К итерации 100 метрика 0.273.

Кривая после пика не растёт. Это не ранняя остановка «не доучились».

## Метрики

| split | NDCG | vs [14 - sparse-text](../14%20-%20sparse-text/results.md) | 95% интервал | vs pCTR |
|-------|------|-------|--------|---------|
| A | 0.27396 | -0.00628 | [-0.01144, -0.00120] | +0.01190 |
| B | 0.27501 | -0.00948 | [-0.01472, -0.00439] | +0.01145 |

## Вывод

На сильных признаках и с остановкой по конкурсной метрике LambdaRank всё равно хуже регрессии. Оба интервала ниже нуля. Просадка меньше, чем у [5 - lambdarank](../5%20-%20lambdarank/results.md) и [8 - lambdarank-fixed](../8%20-%20lambdarank-fixed/results.md) относительно их тогдашней базы, но знак тот же. Ранжирующий objective на этом стеке не заменяет регрессию.
