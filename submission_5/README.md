# Сдача 5

Пост-смесь скоров [сдачи 3](../submission_3/README.md) и [сдачи 1](../submission_1/README.md). Внутри выдачи z-нормализация, затем 50/50. Дерево здесь не учится.

Публичный test: NDCG@10 = **0.31016299**.

## Запуск

Сначала прогоните сдачи 3 и 1. Затем из корня репо:

```powershell
$env:PYTHONPATH = "."
cp submission_3/artifacts/test_predictions.csv submission_5/artifacts/neighbor.csv
cp submission_1/artifacts/test_predictions.csv submission_5/artifacts/ce_list.csv
uv run python submission_5/01_mix.py
uv run python submission_5/03_validate.py
uv run python data/pack_submission.py submission_5/submission.csv --candidates data/test.csv --output submission_5/submission-top10.txt
uv run python submission_5/04_check_pack.py
```
