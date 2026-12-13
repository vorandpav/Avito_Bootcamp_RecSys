# Avito Bootcamp RecSys

Ранжирование объявлений в поиске: предсказать score для пар
`search_id, item_id`, метрика NDCG@10.

## Данные

```powershell
uv sync
uv run scripts/data.py
```

## Общий код

- `src/data.py`: чтение CSV и temporal split (A: дни 0-2, проверка на дне 3; B: дни 0-3, проверка на дне 4)
- `src/metric.py`: NDCG@10 и сравнение с pCTR

## Сдачи

Упакованные пайплайны: [`SUBMISSIONS.md`](SUBMISSIONS.md). Лучший публичный балл: [`submission_7`](submission_7/README.md), NDCG@10 **0.31125501** (смесь двух моделей, которые смотрят pCTR той же карточки в других показах). Модель только по текущему показу, без pCTR из test: [`submission_1`](submission_1/README.md), **0.29069444**.

## Эксперименты

Каждый эксперимент: папка `experiments/N - name/` с шагами  
`01_features.py`, `02_dataset.py`, `03_model.py`, `04_eval.py`,  
плюс `results.md` и `metrics.csv`.  
Журнал серии: [`experiments/README.md`](experiments/README.md).

## EDA

Ноутбук: [`notebooks/eda.ipynb`](notebooks/eda.ipynb).

```powershell
uv run jupyter lab
```
