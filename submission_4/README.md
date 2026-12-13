# Сдача 4

Пост-смесь скоров [сдачи 3](../submission_3/README.md) и [сдачи 2](../submission_2/README.md). Внутри выдачи оба скора z-нормализуются, затем 50/50. Дерево здесь не учится.

Публичный test: NDCG@10 = **0.31084362** (слабее чистого соседа).

## Запуск

Сначала прогоните сдачи 3 и 2. Затем из корня репо:

```powershell
$env:PYTHONPATH = "."
cp submission_3/artifacts/test_predictions.csv submission_4/artifacts/neighbor.csv
cp submission_2/artifacts/test_predictions.csv submission_4/artifacts/pool.csv
uv run python submission_4/01_mix.py
uv run python submission_4/03_validate.py
uv run python data/pack_submission.py submission_4/submission.csv --candidates data/test.csv --output submission_4/submission-top10.txt
uv run python submission_4/04_check_pack.py
```
