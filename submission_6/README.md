# Сдача 6

Тот же сосед, что в [сдаче 3](../submission_3/README.md), но без двух признаков недавней истории просмотров (`user_item_hours_since_view`, `user_logcat_hours_since_view`). С дня 9 на test это окно уже не то, что было на обучении, признаки устаревают. Гипотеза была, что дерево на них переобучается.

Протокол как у [сдачи 3](../submission_3/README.md). `00_score.py` повторяет артефакты [20 - ce-feature](../experiments/20%20-%20ce-feature/results.md). День 4 выбирает число деревьев, затем обучение на днях 0-4.

Публичный test: NDCG@10 = **0.31023504**, слабее сдачи 3.

## Запуск

```powershell
$env:PYTHONPATH = "."
uv run python submission_6/00_score.py
uv run python submission_6/01_day4.py
uv run python submission_6/02_train.py
uv run python submission_6/03_validate.py
uv run python data/pack_submission.py submission_6/submission.csv --candidates data/test.csv --output submission_6/submission-top10.txt
uv run python submission_6/04_check_pack.py
```
