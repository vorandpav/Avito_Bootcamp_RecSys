# Сдача 1

Публичный test: NDCG@10 = **0.29069444**.

## Идея

Дерево LightGBM (L2-регрессия по сырому `target`) ранжирует объявления внутри выдачи. Кроме полей CSV (цена, возраст, категория, локация, pCTR, история просмотров) в модели:

- положение и z-score pCTR и цены внутри той же выдачи;
- длины запроса и заголовка, перекрытие слов и символов;
- BM25 и символьный TF-IDF запроса к заголовку (словарь только по train);
- logit кросс-энкодера `BAAI/bge-reranker-v2-m3` по паре запрос–заголовок и его ранг / z-score / разрыв / min-max **внутри выдачи**.

Самостоятельный кросс-энкодер ранжирует хуже дерева; как признак внутри выдачи он даёт прирост.

## Подготовка данных

`00_score.py` повторяет артефакты эксперимента [20 - ce-feature](../experiments/20%20-%20ce-feature/results.md). Нужна видеокарта, на train около 40 минут.

Дальше скрипты считают словари BM25 и TF-IDF по заголовкам дней 0-3 и применяют это дерево.

## Запуск

Из корня репо:

```powershell
$env:PYTHONPATH = "."
uv run python submission_1/00_score.py
uv run python submission_1/01_day4.py
uv run python submission_1/02_test.py
uv run python submission_1/03_validate.py
uv run python data/pack_submission.py submission_1/submission.csv --candidates data/test.csv --output submission_1/submission-top10.txt
uv run python submission_1/04_check_pack.py
```
