# Сдача 3

Публичный test: NDCG@10 = **0.31099232**.

## Идея

Две выдачи с несколькими общими объявлениями должны иметь близкий уровень pCTR. Для текущего показа берётся соседняя выдача с наибольшей долей пересечения (небольшой приоритет того же дня и близкого возраста карточки). Сдвиг считается по общим объявлениям **кроме текущего**; в граф входят только объявления с 2–64 показами; соседи — выдачи хотя бы с двумя общими. Метки не читаются. В обучение соседа входит pCTR test, как в пуле сдачи 2.

Дерево — L2-регрессия по `target`. Число деревьев замораживается на дне 4, затем обучение на днях **0–4**.

## Подготовка данных

`00_score.py` повторяет артефакты эксперимента [20 - ce-feature](../experiments/20%20-%20ce-feature/results.md). Нужна видеокарта, на train около 40 минут.

Дальше дерево учится здесь: `01_day4` выбирает число деревьев на дне 4, `02_train` учит модель на днях 0-4.

## Запуск

```powershell
$env:PYTHONPATH = "."
uv run python submission_3/00_score.py
uv run python submission_3/01_day4.py
uv run python submission_3/02_train.py
uv run python submission_3/03_validate.py
uv run python data/pack_submission.py submission_3/submission.csv --candidates data/test.csv --output submission_3/submission-top10.txt
uv run python submission_3/04_check_pack.py
```
