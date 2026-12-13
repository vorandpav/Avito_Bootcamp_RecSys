# Сдача 2

Публичный test: NDCG@10 = **0.30810057**.

## Идея

Оценка pCTR на показе — чужое ранжирование. Если то же объявление в другом показе имеет другой pCTR, текущую карточку завысили или занизили относительно неё самой. В признаки идут среднее logit(pCTR) по остальным показам этого `item_id` в train **и test**, число таких показов и остаток текущего logit. Метки действий для этого не нужны: в пул попадает только pCTR.

Весь `test.csv` на буткемпе уже выдан, меток в нём нет, только pCTR. Поэтому pCTR тестовых показов той же карточки можно взять в признак. Так нельзя было бы ранжировать в живом поиске «прямо сейчас». Модель только по текущему показу — [сдача 1](../submission_1/README.md).

Дерево — снова L2-регрессия по `target`. Число деревьев выбирается на дне 4 (early stopping), затем модель учится заново на днях **0–4** с этим числом деревьев и не подбирает его ещё раз.

## Подготовка данных

`00_score.py` повторяет артефакты эксперимента [20 - ce-feature](../experiments/20%20-%20ce-feature/results.md). Нужна видеокарта, на train около 40 минут.

Дальше дерево учится здесь: `01_day4` выбирает число деревьев на дне 4, `02_train` учит модель на днях 0-4.

## Запуск

```powershell
$env:PYTHONPATH = "."
uv run python submission_2/00_score.py
uv run python submission_2/01_day4.py
uv run python submission_2/02_train.py
uv run python submission_2/03_validate.py
uv run python data/pack_submission.py submission_2/submission.csv --candidates data/test.csv --output submission_2/submission-top10.txt
uv run python submission_2/04_check_pack.py
```
