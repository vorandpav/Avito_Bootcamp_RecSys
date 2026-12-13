# 31 - neighbor-no-hours

## Идея

В [22 - temporal-audit](../22%20-%20temporal-audit/results.md) с дня 9 на test обрезаны часы с последнего просмотра. Здесь тот же сосед, что в [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md), без `user_item_hours_since_view` и `user_logcat_hours_since_view`. Сдача — [`submission_6`](../../submission_6/README.md).

## Этапы

- `01_features.py` — как в [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md), из пула вынуты два столбца часов.
- `02_dataset.py` — как в [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md).
- `03_model.py` — как в [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md): `pool` и `neighbor` на этой матрице.
- `04_eval.py` — NDCG@10, paired Δ к своему `pool` и к pCTR. Bootstrap 2000, seed 2026.

## Лог обучения

| вариант | A iter / с | B iter / с |
|---------|------------|------------|
| pool | 454 / 46 | 766 / 75 |
| neighbor | 571 / 53 | 986 / 91 |

## Метрики

| вариант | A | vs pool | B | vs pool |
|---------|---|--------|---|--------|
| pool | 0.31064 | — | 0.33386 | — |
| neighbor | **0.31484** | **+0.0042 [+0.0016, +0.0069]** | **0.33732** | **+0.0035 [+0.0006, +0.0064]** |

Для сравнения сосед из [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md): 0.31418 / 0.33789.

## Вывод

Часы почти ничего не держат: день 3 чуть выше [28 - overlap-neighbor](../28%20-%20overlap-neighbor/results.md), день 4 чуть ниже, оба интервала к своему пулу выше нуля. На публичном test [`submission_6`](../../submission_6/README.md) (**0.31024**) слабее [`submission_3`](../../submission_3/README.md) (**0.31099**). В финальную смесь не брали.
