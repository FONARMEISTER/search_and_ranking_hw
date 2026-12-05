# Версия 1. CatBoost

CatBoostRanker с YetiRank объединяет 23 признака запроса и страницы. Среди них BM25F, совпадения в заголовке и фрагментах текста, а также косинусное сходство эмбеддингов запроса и заголовка RuBERT-tiny2. Обучение использует 11 634 запроса. На остальных 2 909 размеченных запросах CatBoost получил **0,60644 nDCG@10**.

[Файл CatBoost для Kaggle](submission.csv) · [Сравнение трёх нейросетей с CatBoost](../comparison/README.md) · [Общая презентация](../neural/MiniLM.pptx)

## Данные и запуск

Илья Саранцев, Kaggle **ilyasarantsev**. Распакуйте шесть файлов финального конкурса в `data/project` из корня репозитория. Корпус занимает около 16,8 ГБ. На первом запуске без кэша признаков потребуется закреплённая открытая модель RuBERT-tiny2. Команды рассчитаны на Python 3.12. [Приглашение на Kaggle](https://www.kaggle.com/t/cc1cd78712d742e6873be32536efa54e) · [Конкурсные файлы](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data) · [Веса RuBERT](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae)

```bash
python -m pip install -r project/baseline/requirements.txt
python project/baseline/solution.py data/project --model-dir project/comparison/model \
  --cache-dir data/project-cache --submission_file data/catboost-replay.csv
```

Для нового обучения опустите `--model-dir`, укажите `--output-dir data/catboost-fit` и путь для нового CSV. Все 350 итераций используют только обучающие запросы. Побайтовое воспроизведение опубликованного CSV проверено из сохранённых весов.

Предыдущие исследования признаков, их отчёт, базовая презентация и каталог `model/` здесь относятся к прежнему разбиению. Ключ `--legacy-experiment` воспроизводит тот эксперимент. [Архив с исходными результатами](https://github.com/FONARMEISTER/search_and_ranking_hw/tree/700f069/project/baseline)
