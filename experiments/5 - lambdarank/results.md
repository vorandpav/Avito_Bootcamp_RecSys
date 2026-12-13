# 5 - lambdarank

## Идея

Фичи из [4 - listwise-feats](../4%20-%20listwise-feats/results.md) работают. Меняем objective на `lambdarank`: учим порядок
внутри `search_id`, label = {0→0, 1→1, 3→2}.

## Этапы

- `01_features.py` — идентичен [4 - listwise-feats](../4%20-%20listwise-feats/results.md).
- `02_dataset.py` — как в [4 - listwise-feats](../4%20-%20listwise-feats/results.md), отличается: сортировка train по `search_id`,
label map 0/1/2, `group` = размеры выдач.
- `03_model.py` — `objective=lambdarank`, `metric=ndcg@10`, early stopping=50.
- `04_eval.py` — идентичен [1 - baseline](../1%20-%20baseline/results.md).

## Лог обучения

| split | best_iteration | training_seconds |
|-------|----------------|------------------|
| A | 6 | 6.5 |
| B | 10 | 8.4 |

Early stopping на 6–10 деревьях — модель почти не учится.

## Метрики

| split | model NDCG@10 | pCTR | delta | 95% интервал |
|-------|---------------|------|-------|--------|
| A | 0.26404 | 0.26206 | +0.00198 | [-0.00245, 0.00672] |
| B | 0.26511 | 0.26356 | +0.00155 | [-0.00279, 0.00652] |

## Вывод

**Неудачный / недообучение** относительно [4 - listwise-feats](../4%20-%20listwise-feats/results.md). LambdaRank с дефолтными  
параметрами и early stopping по внутреннему NDCG останавливается слишком рано  
и проигрывает regression+listwise. Возможные причины: несоответствие eval  
label map vs raw-gain NDCG конкурса; слишком агрессивный early stopping;  
нужны другие `label_gain` / больше `num_leaves`.
