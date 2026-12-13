# Сдачи

Каждая папка `submission_N/` со своим кодом, без импортов из `experiments/`. Данные: `data/train.csv.gz`, `data/test.csv.gz`.

Сдачи 1, 2, 3 и 6 начинают с `00_score.py`: артефакты как в [20 - ce-feature](experiments/20%20-%20ce-feature/results.md). Сдача 1 там же учит дерево на днях 0-3. Сдачи 2, 3 и 6 дерево учат у себя на днях 0-4. Сдачи 4, 5 и 7 смесь скоров предыдущих сдач. Подробности в README папки.

| # | Папка | Откуда идея | Что сдаём | Обучение | Публичный NDCG@10 |
|---|--------|-------------|-----------|----------|-------------------|
| 1 | [submission_1](submission_1/README.md) | [20 - ce-feature](experiments/20%20-%20ce-feature/results.md) | признаки текущего показа, в том числе кросс-энкодер внутри выдачи | дни 0-3 | **0.29069444** |
| 2 | [submission_2](submission_2/README.md) | [25 - pctr-context](experiments/25%20-%20pctr-context/results.md) | плюс pCTR той же карточки в других показах (train и test) | дни 0–4, 507 деревьев | **0.30810057** |
| 3 | [submission_3](submission_3/README.md) | [28 - overlap-neighbor](experiments/28%20-%20overlap-neighbor/results.md) | плюс ближайшая выдача с общими объявлениями | дни 0–4, 794 дерева | **0.31099232** |
| 4 | [submission_4](submission_4/README.md) | скоры 3 и 2 | смесь 50/50 внутри выдачи | нет | **0.31084362** |
| 5 | [submission_5](submission_5/README.md) | скоры 3 и 1 | смесь 50/50 внутри выдачи | нет | **0.31016299** |
| 6 | [submission_6](submission_6/README.md) | [31 - neighbor-no-hours](experiments/31%20-%20neighbor-no-hours/results.md) | как сдача 3, без истории просмотров, которая на test устаревает | дни 0-4, 799 деревьев | **0.31023504** |
| 7 | [submission_7](submission_7/README.md) | скоры 3 и 2 | смесь 70% сдачи 3 и 30% сдачи 2 | нет | **0.31125501** |

Порядок запуска в README папки. 
