# Версия 2. Многоязычная MiniLM-L12

Для каждой пары «запрос — страница» кросс-энкодер читает запрос, заголовок и выбранный фрагмент страницы. Порядок выдачи задаёт только выход MiniLM. На полном разбиении 80/20 лучшей стала эпоха 10 с **0,63444 nDCG@10** на 2 909 валидационных запросах. Модель обучалась на остальных 11 634 размеченных запросах. В тесте Kaggle 2 000 отдельных запросов.

Эту модель выбрали за совпадение исходной задачи с VK MARCO. Чекпойнт уже ранжировал фрагменты на многоязычном mMARCO, включая русский язык, и выдаёт один балл для пары «запрос — документ». При 12 слоях ширины 384 он помещается на локальном GPU. Так мы смогли измерить, как меняется качество ранжирования при замене CatBoost на MiniLM-L12. [Карточка MiniLM-L12](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)

[Файл MiniLM для Kaggle](submission.csv) · [Сравнение с CatBoost](../comparison/README.md) · [История эпох и веса](model/independent-80-20/minilm.json)

## Отдельный запуск MiniLM

Из корня полного репозитория распакуйте конкурсные файлы в `data/project` и установите зависимости в окружение Python 3.12. Опубликованные параметры последнего блока и головы находятся в `project/neural/model/independent-80-20`. Базовый многоязычный MiniLM загружается с Hugging Face из закреплённой ревизии. Ключ `--source` принимает локальную копию этой ревизии. [Данные](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data) · [Базовый MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825)

```bash
python -m pip install -r project/neural/requirements.txt
python project/neural/solution.py data/project --replay --device mps \
  --submission_file data/minilm-replay.csv
```

Доступны также `cpu` и `cuda`. В исходной среде Apple M4 Pro ключ `--strict-replay` проверяет побайтовое совпадение CSV. Чтобы обучить только MiniLM заново, выполните:

```bash
python project/neural/solution.py data/project --train --device mps \
  --output-dir data/minilm-fit --submission_file data/minilm-fit/submission.csv
```
