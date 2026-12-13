# Сдача 7

Лучший публичный балл серии. Та же пост-смесь, что [сдача 4](../submission_4/README.md): скоры [сдачи 3](../submission_3/README.md) с весом 0.7 и [сдачи 2](../submission_2/README.md) с весом 0.3. Внутри выдачи каждый скор z-нормализуется.

Публичный test: NDCG@10 = **0.31125501**.

## Запуск

Сначала прогоните сдачи 3 и 2. Затем из корня репо:

```powershell
$env:PYTHONPATH = "."
cp submission_3/artifacts/test_predictions.csv submission_7/artifacts/neighbor.csv
cp submission_2/artifacts/test_predictions.csv submission_7/artifacts/pool.csv
uv run python submission_7/01_mix.py
uv run python submission_7/03_validate.py
uv run python data/pack_submission.py submission_7/submission.csv --candidates data/test.csv --output submission_7/submission-top10.txt
uv run python submission_7/04_check_pack.py
```
